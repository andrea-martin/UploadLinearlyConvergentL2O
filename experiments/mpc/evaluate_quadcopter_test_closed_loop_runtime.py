"""Compare PGD and learned PGD by measured solve time and closed-loop cost.

The saved episode split supplies paired initial states, constant-yaw targets,
and disturbance sequences. Each controller evolves its own closed-loop state.
All QPs are cold-started, solved at batch size one, and timed in inference mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.mpc.evaluate_quadcopter_closed_loop import (
    _build_model,
    parse_budgets,
)
from l2o.evaluation import run_timed_mpc_episode, simulate_mpc_closed_loop
from l2o.models import OptimizerFeatureScales
from l2o.tasks import build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DEFAULT_CHECKPOINTS = tuple(
    Path(
        "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/"
        f"seed_{seed}/best.pt"
    )
    for seed in (86001, 86002, 86003)
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/"
    "test_closed_loop_runtime_pgd_vs_learned"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        default=DEFAULT_CHECKPOINTS,
        help="Frozen learned-PGD checkpoints (default: the three rollout-trained seeds).",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--budgets", type=parse_budgets, default=(5, 10, 20, 50, 100, 200))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--control-horizon", type=int, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the closed-loop figure from the saved summary without rerunning episodes.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timing_summary(values: np.ndarray) -> dict[str, float]:
    flat = values.reshape(-1)
    return {
        "mean_seconds": float(flat.mean()),
        "median_seconds": float(np.median(flat)),
        "p95_seconds": float(np.quantile(flat, 0.95)),
        "maximum_seconds": float(flat.max()),
    }


def _save_progress(path: Path, **arrays: np.ndarray) -> None:
    """Atomically save completed episodes without publishing partial final results."""

    temporary = path.with_name("progress.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def aggregate_results(
    *,
    budgets: np.ndarray,
    osqp_cost: np.ndarray,
    pgd_cost: np.ndarray,
    learned_cost: np.ndarray,
    pgd_solver_seconds: np.ndarray,
    learned_solver_seconds: np.ndarray,
    pgd_online_seconds: np.ndarray,
    learned_online_seconds: np.ndarray,
) -> list[dict]:
    """Summarize paired episodes and all actual batch-one control solves."""

    reference_mean = float(osqp_cost.mean())
    if not np.isfinite(reference_mean) or reference_mean <= 0:
        raise ValueError("The mean OSQP closed-loop cost must be positive and finite.")
    rows = []
    for budget_index, budget in enumerate(budgets):
        pgd_mean_cost = float(pgd_cost[budget_index].mean())
        learned_mean_cost_by_seed = learned_cost[:, budget_index].mean(axis=1)
        pgd_solver = _timing_summary(pgd_solver_seconds[budget_index])
        learned_solver_by_seed = [
            _timing_summary(values)
            for values in learned_solver_seconds[:, budget_index]
        ]
        pgd_online = _timing_summary(pgd_online_seconds[budget_index])
        learned_online_by_seed = [
            _timing_summary(values)
            for values in learned_online_seconds[:, budget_index]
        ]
        rows.append(
            {
                "iterations": int(budget),
                "pgd_mean_closed_loop_cost": pgd_mean_cost,
                "pgd_cost_over_osqp": pgd_mean_cost / reference_mean,
                "pgd_solver_timing": pgd_solver,
                "pgd_online_timing": pgd_online,
                "learned_mean_closed_loop_cost_by_seed": learned_mean_cost_by_seed.tolist(),
                "learned_mean_closed_loop_cost": float(learned_mean_cost_by_seed.mean()),
                "learned_cost_over_osqp_by_seed": (
                    learned_mean_cost_by_seed / reference_mean
                ).tolist(),
                "learned_cost_over_osqp": float(
                    learned_mean_cost_by_seed.mean() / reference_mean
                ),
                "learned_solver_timing_by_seed": learned_solver_by_seed,
                "learned_online_timing_by_seed": learned_online_by_seed,
                "learned_mean_solver_time_seconds": float(
                    np.mean([item["mean_seconds"] for item in learned_solver_by_seed])
                ),
                "learned_mean_online_time_seconds": float(
                    np.mean([item["mean_seconds"] for item in learned_online_by_seed])
                ),
            }
        )
    return rows


def _plot_summary(rows: list[dict], *, path: Path) -> None:
    budgets = np.asarray([row["iterations"] for row in rows])
    pgd_cost = np.asarray([row["pgd_cost_over_osqp"] for row in rows])
    learned_cost_by_seed = np.asarray(
        [row["learned_cost_over_osqp_by_seed"] for row in rows]
    ).T
    figure, axis = plt.subplots(figsize=(6.2, 3.5))
    axis.plot(budgets, pgd_cost, "o-", color="tab:blue", label="PGD")
    if learned_cost_by_seed.shape[0] > 1:
        axis.fill_between(
            budgets,
            learned_cost_by_seed.min(axis=0),
            learned_cost_by_seed.max(axis=0),
            color="tab:green",
            alpha=0.15,
            linewidth=0,
            label="Learned PGD seed range",
        )
    axis.plot(
        budgets,
        learned_cost_by_seed.mean(axis=0),
        "o-",
        color="tab:green",
        linewidth=2,
        label="Learned PGD mean",
    )
    axis.axhline(1, color="black", linestyle="--", label="OSQP reference")
    axis.set_xlabel("Iteration count per MPC step")
    axis.set_ylabel("Mean normalized closed-loop cost")
    axis.set_xlim(left=0)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_evaluation(args: argparse.Namespace) -> tuple[Path, dict]:
    checkpoints = tuple(args.checkpoints)
    if not checkpoints or len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Provide at least one distinct checkpoint.")
    if args.episodes is not None and args.episodes <= 0:
        raise ValueError("episodes must be positive.")
    if args.control_horizon is not None and args.control_horizon <= 0:
        raise ValueError("control_horizon must be positive.")
    if args.threads <= 0 or args.warmup_steps < 0:
        raise ValueError("threads must be positive and warmup-steps nonnegative.")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be used together.")
    if not args.budgets or any(budget <= 0 for budget in args.budgets):
        raise ValueError("The timed comparison requires positive iteration budgets.")
    output_dir = args.output_dir or (
        DEFAULT_OUTPUT_DIR
        if args.split == "test"
        else DEFAULT_OUTPUT_DIR.parent / "validation_closed_loop_runtime"
    )
    artifacts = (
        output_dir / "run_manifest.json",
        output_dir / "progress.npz",
        output_dir / "summary.json",
        output_dir / "raw_metrics.npz",
        output_dir / "closed_loop_cost_vs_iterations.png",
    )
    if args.resume and not (output_dir / "run_manifest.json").exists():
        raise FileNotFoundError("No run_manifest.json exists to resume.")
    if not args.resume and not args.overwrite and any(path.exists() for path in artifacts):
        raise FileExistsError(
            f"Output already exists in {output_dir}; use --resume, --overwrite, or another directory."
        )

    checkpoint_payloads = [load_checkpoint(path, map_location="cpu") for path in checkpoints]
    first_config = checkpoint_payloads[0]["experiment_config"]
    prediction_horizon = int(first_config["task"]["prediction_horizon"])
    dataset_dir = args.dataset_dir or Path(first_config["task"]["dataset_dir"])
    for payload in checkpoint_payloads[1:]:
        config = payload["experiment_config"]
        if int(config["task"]["prediction_horizon"]) != prediction_horizon:
            raise ValueError("All checkpoints must use the same prediction horizon.")
        if Path(config["task"]["dataset_dir"]) != Path(first_config["task"]["dataset_dir"]):
            raise ValueError("All checkpoints must use the same rollout dataset.")

    problem = build_quadcopter_mpc_benchmark(
        horizon=prediction_horizon, dtype=torch.float64
    ).problem
    dataset_path = dataset_dir / f"{args.split}.pt"
    dataset, payload = load_rollout_dataset(dataset_path, problem=problem)
    episode_count = dataset.episode_count if args.episodes is None else args.episodes
    control_horizon = (
        dataset.control_horizon if args.control_horizon is None else args.control_horizon
    )
    if episode_count > dataset.episode_count:
        raise ValueError("episodes exceeds the saved split size.")
    if control_horizon > dataset.control_horizon:
        raise ValueError("control-horizon exceeds the saved rollout horizon.")
    tensors = payload["tensors"]
    initial_states = tensors["initial_states"][:episode_count].to(torch.float64)
    references = tensors["reference_states"][:episode_count].to(torch.float64)
    disturbances = tensors["disturbances"][:episode_count, :control_horizon].to(torch.float64)

    models = []
    scales = []
    for checkpoint_path, checkpoint in zip(checkpoints, checkpoint_payloads, strict=True):
        scaling = checkpoint["experiment_config"].get("feature_scaling")
        if not isinstance(scaling, dict) or scaling.get("mode") != "fixed_training_quantile":
            raise ValueError(f"Missing fixed training feature scales: {checkpoint_path}")
        feature_scales = OptimizerFeatureScales.from_dict(scaling["scales"])
        model = _build_model(checkpoint, problem.control_dimension)
        if next(model.parameters()).dtype != torch.float64:
            raise ValueError("The timed comparison requires float64 checkpoints.")
        load_checkpoint(checkpoint_path, model=model, map_location="cpu")
        model.eval()
        models.append(model)
        scales.append(feature_scales)

    osqp_cost = None
    if control_horizon == dataset.control_horizon:
        osqp_cost = tensors["total_closed_loop_costs"][:episode_count].numpy().astype(np.float64)
    else:
        with torch.no_grad():
            reference_cost = simulate_mpc_closed_loop(
                problem,
                initial_state=initial_states,
                disturbances=disturbances,
                optimization_budget=None,
                reference_state=references,
                solver="osqp",
            )
        osqp_cost = reference_cost.total_cost.numpy()

    budgets = np.asarray(args.budgets, dtype=np.int64)
    shape = (len(budgets), episode_count)
    timed_shape = (*shape, control_horizon)
    learned_shape = (len(models), *shape)
    learned_timed_shape = (len(models), *timed_shape)
    pgd_cost = np.full(shape, np.nan)
    pgd_solver_seconds = np.full(timed_shape, np.nan)
    pgd_online_seconds = np.full(timed_shape, np.nan)
    learned_cost = np.full(learned_shape, np.nan)
    learned_solver_seconds = np.full(learned_timed_shape, np.nan)
    learned_online_seconds = np.full(learned_timed_shape, np.nan)
    pgd_max_violation = np.full(shape, np.nan)
    learned_max_violation = np.full(learned_shape, np.nan)
    completed_episodes = np.zeros(shape, dtype=bool)

    manifest = {
        "schema_version": 1,
        "split": args.split,
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "checkpoints": [
            {"path": str(path), "sha256": _sha256(path)} for path in checkpoints
        ],
        "budgets": budgets.tolist(),
        "episodes": episode_count,
        "control_horizon": control_horizon,
        "threads": args.threads,
        "warmup_steps": args.warmup_steps,
        "cold_start": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    progress_path = output_dir / "progress.npz"
    if args.resume:
        with manifest_path.open("r", encoding="utf-8") as stream:
            saved_manifest = json.load(stream)
        if saved_manifest != manifest:
            raise ValueError("The existing run manifest does not match the requested inputs.")
        with np.load(progress_path) as progress:
            for name, target in (
                ("pgd_cost", pgd_cost),
                ("pgd_solver_seconds", pgd_solver_seconds),
                ("pgd_online_seconds", pgd_online_seconds),
                ("learned_cost", learned_cost),
                ("learned_solver_seconds", learned_solver_seconds),
                ("learned_online_seconds", learned_online_seconds),
                ("pgd_max_violation", pgd_max_violation),
                ("learned_max_violation", learned_max_violation),
                ("completed_episodes", completed_episodes),
            ):
                source = progress[name]
                if source.shape != target.shape:
                    raise ValueError(f"Saved progress shape for {name} does not match.")
                target[...] = source
    else:
        with manifest_path.open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")

    progress_arrays = {
        "pgd_cost": pgd_cost,
        "pgd_solver_seconds": pgd_solver_seconds,
        "pgd_online_seconds": pgd_online_seconds,
        "learned_cost": learned_cost,
        "learned_solver_seconds": learned_solver_seconds,
        "learned_online_seconds": learned_online_seconds,
        "pgd_max_violation": pgd_max_violation,
        "learned_max_violation": learned_max_violation,
        "completed_episodes": completed_episodes,
    }
    if not args.resume:
        _save_progress(progress_path, **progress_arrays)

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    try:
        if args.warmup_steps:
            warm_disturbances = disturbances[0, :1]
            for method_index in range(len(models) + 1):
                for _ in range(args.warmup_steps):
                    run_timed_mpc_episode(
                        problem,
                        initial_state=initial_states[0],
                        reference_state=references[0],
                        disturbances=warm_disturbances,
                        method="pgd" if method_index == 0 else "learned",
                        iterations=int(max(budgets)),
                        model=None if method_index == 0 else models[method_index - 1],
                        feature_scales=None if method_index == 0 else scales[method_index - 1],
                    )
        for budget_index, budget in enumerate(budgets):
            for episode_index in range(episode_count):
                if completed_episodes[budget_index, episode_index]:
                    continue
                # Rotate method order to reduce systematic CPU warm-up bias.
                method_order = [
                    (episode_index + offset) % (len(models) + 1)
                    for offset in range(len(models) + 1)
                ]
                for method_index in method_order:
                    result = run_timed_mpc_episode(
                        problem,
                        initial_state=initial_states[episode_index],
                        reference_state=references[episode_index],
                        disturbances=disturbances[episode_index],
                        method="pgd" if method_index == 0 else "learned",
                        iterations=int(budget),
                        model=None if method_index == 0 else models[method_index - 1],
                        feature_scales=None if method_index == 0 else scales[method_index - 1],
                    )
                    if method_index == 0:
                        pgd_cost[budget_index, episode_index] = result.total_cost
                        pgd_solver_seconds[budget_index, episode_index] = result.solver_seconds.numpy()
                        pgd_online_seconds[budget_index, episode_index] = result.online_seconds.numpy()
                        pgd_max_violation[budget_index, episode_index] = result.maximum_input_violation
                    else:
                        seed_index = method_index - 1
                        learned_cost[seed_index, budget_index, episode_index] = result.total_cost
                        learned_solver_seconds[seed_index, budget_index, episode_index] = result.solver_seconds.numpy()
                        learned_online_seconds[seed_index, budget_index, episode_index] = result.online_seconds.numpy()
                        learned_max_violation[seed_index, budget_index, episode_index] = result.maximum_input_violation
                completed_episodes[budget_index, episode_index] = True
                if (episode_index + 1) % 8 == 0 or episode_index + 1 == episode_count:
                    _save_progress(progress_path, **progress_arrays)
                    print(
                        f"Budget {int(budget)}: {episode_index + 1}/{episode_count} episodes",
                        flush=True,
                    )
            print(f"Finished budget {int(budget)} ({budget_index + 1}/{len(budgets)})", flush=True)
    finally:
        torch.set_num_threads(previous_threads)

    if not completed_episodes.all():
        raise RuntimeError("The evaluation ended with incomplete episodes.")
    for name, array in progress_arrays.items():
        if name != "completed_episodes" and not np.isfinite(array).all():
            raise RuntimeError(f"The completed evaluation contains nonfinite {name}.")

    rows = aggregate_results(
        budgets=budgets,
        osqp_cost=osqp_cost,
        pgd_cost=pgd_cost,
        learned_cost=learned_cost,
        pgd_solver_seconds=pgd_solver_seconds,
        learned_solver_seconds=learned_solver_seconds,
        pgd_online_seconds=pgd_online_seconds,
        learned_online_seconds=learned_online_seconds,
    )
    summary = {
        "split": args.split,
        "test_split_used": args.split == "test",
        "dataset_path": str(dataset_path),
        "dataset_sha256": manifest["dataset_sha256"],
        "checkpoints": manifest["checkpoints"],
        "episodes": episode_count,
        "control_horizon": control_horizon,
        "prediction_horizon": prediction_horizon,
        "cold_start": True,
        "batch_size": 1,
        "budgets": budgets.tolist(),
        "osqp_mean_closed_loop_cost": float(osqp_cost.mean()),
        "timing_boundary": (
            "solver_seconds includes optimizer initialization, PGD steps, "
            "and learned feature/network evaluation, but excludes QP assembly, "
            "cost accounting, and plant propagation. online_seconds also "
            "includes state-dependent condensed-QP assembly."
        ),
        "software_and_hardware": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "processor": platform.processor(),
            "machine": platform.machine(),
            "system": platform.platform(),
            "torch_threads": args.threads,
        },
        "results_by_budget": rows,
        "maximum_planned_input_violation": float(
            max(np.max(pgd_max_violation), np.max(learned_max_violation))
        ),
    }

    np.savez_compressed(
        output_dir / "raw_metrics.npz",
        budgets=budgets,
        osqp_cost=osqp_cost,
        pgd_cost=pgd_cost,
        learned_cost=learned_cost,
        pgd_solver_seconds=pgd_solver_seconds,
        learned_solver_seconds=learned_solver_seconds,
        pgd_online_seconds=pgd_online_seconds,
        learned_online_seconds=learned_online_seconds,
        pgd_max_violation=pgd_max_violation,
        learned_max_violation=learned_max_violation,
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    _plot_summary(rows, path=output_dir / "closed_loop_cost_vs_iterations.png")
    return output_dir, summary


def main() -> None:
    args = parse_args()
    if args.plot_only:
        output_dir = args.output_dir or DEFAULT_OUTPUT_DIR
        with (output_dir / "summary.json").open(encoding="utf-8") as stream:
            summary = json.load(stream)
        figure_path = output_dir / "closed_loop_cost_vs_iterations.png"
        _plot_summary(summary["results_by_budget"], path=figure_path)
        print(f"Saved {figure_path}")
        return
    output_dir, summary = run_evaluation(args)
    print("Budget | PGD/OSQP | Learned/OSQP | PGD solve ms | Learned solve ms")
    print("-------+----------+--------------+--------------+-----------------")
    for row in summary["results_by_budget"]:
        print(
            f"{row['iterations']:6d} | "
            f"{row['pgd_cost_over_osqp']:8.4f} | "
            f"{row['learned_cost_over_osqp']:12.4f} | "
            f"{1e3 * row['pgd_solver_timing']['mean_seconds']:12.3f} | "
            f"{1e3 * row['learned_mean_solver_time_seconds']:15.3f}"
        )
    print(f"Saved raw data, summary, and figure to {output_dir}")


if __name__ == "__main__":
    main()

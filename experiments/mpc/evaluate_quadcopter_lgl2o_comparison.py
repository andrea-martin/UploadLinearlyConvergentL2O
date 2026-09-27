"""Paired evaluation of PGD, ExpL2O, NoConvL2O, and MPC LGL2O.

All methods use the same saved OSQP-rollout split. In closed loop,
each controller evolves its own states but receives exactly the same episode
initial state, reference, and disturbance sequence. Runs are cold-started.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.mpc.evaluate_quadcopter_closed_loop import _build_model, parse_budgets
from experiments.mpc.evaluate_quadcopter_test_closed_loop_runtime import (
    _save_progress,
    _sha256,
)
from l2o.evaluation import run_timed_mpc_episode, simulate_mpc_closed_loop
from l2o.models import ConstantRecurrentAugmentation, OptimizerFeatureScales
from l2o.rollouts import rollout_augmented_pgd, rollout_mpc_lgl2o
from l2o.tasks import MPCBatch, build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DECAYING_ROOT = Path("outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256")
NONDECAYING_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_h50_nondecaying_multiseed_256"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_h50_lgl2o_validation"
)
DEFAULT_TEST_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_h50_lgl2o_test"
)
SEEDS = (86001, 86002, 86003)
METHODS = ("pgd", "ours", "augl2o", "lgl2o")
LABELS = {
    "pgd": "PGD",
    "ours": "ExpL2O (ours)",
    "augl2o": "NoConvL2O",
    "lgl2o": "LGL2O",
}
COLORS = {
    "pgd": "#1f77b4",
    "ours": "#2ca02c",
    "augl2o": "#d62728",
    "lgl2o": "#9467bd",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decaying-root", type=Path, default=DECAYING_ROOT)
    parser.add_argument("--nondecaying-root", type=Path, default=NONDECAYING_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--control-horizon", type=int, default=None)
    parser.add_argument("--qp-budgets", type=parse_budgets, default=(0, 1, 2, 5, 10, 20, 50, 100, 200))
    parser.add_argument("--closed-loop-budgets", type=parse_budgets, default=(0, 5, 10, 20, 50, 100, 200))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--mode", choices=("qp", "closed-loop", "both"), default="both")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Redraw closed-loop figures from saved raw metrics without evaluating solvers.",
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = (
            DEFAULT_TEST_OUTPUT_DIR if args.split == "test" else DEFAULT_OUTPUT_DIR
        )
    return args


def _load_models(args):
    decaying_paths = [args.decaying_root / f"seed_{seed}/best.pt" for seed in SEEDS]
    nondecaying_paths = [args.nondecaying_root / f"seed_{seed}/best.pt" for seed in SEEDS]
    all_paths = decaying_paths + nondecaying_paths
    checkpoints = [load_checkpoint(path, map_location="cpu") for path in all_paths]
    reference = checkpoints[0]["experiment_config"]
    control_dimension = 4 * int(reference["task"]["prediction_horizon"])
    models = {"ours": [], "augl2o": []}
    scales = {"ours": [], "augl2o": []}
    for index, (path, checkpoint) in enumerate(zip(all_paths, checkpoints, strict=True)):
        config = checkpoint["experiment_config"]
        for key in ("task", "training", "seeds"):
            expected = (
                reference[key]
                if key != "seeds" else checkpoints[index % len(SEEDS)]["experiment_config"][key]
            )
            if config[key] != expected:
                raise ValueError(f"Incompatible {key} configuration in {path}.")
        scaling = config.get("feature_scaling")
        if scaling != reference.get("feature_scaling"):
            raise ValueError(f"Feature scaling differs in {path}.")
        if int(config["task"]["optimizer_horizon"]) != 50:
            raise ValueError(f"Expected the 50-step training horizon in {path}.")
        if index < len(SEEDS):
            model = _build_model(checkpoint, control_dimension)
            group = "ours"
        else:
            model_config = config["model"]
            if set(model_config) != {
                "hidden_size", "initial_magnitude", "learn_initial_state", "normalize_features"
            }:
                raise ValueError(f"Expected nondecaying model configuration in {path}.")
            dtype = torch.float64 if config["training"]["dtype"] == "float64" else torch.float32
            model = ConstantRecurrentAugmentation(
                input_size=2 * control_dimension + 1,
                hidden_size=int(model_config["hidden_size"]),
                output_size=control_dimension,
                learn_initial_state=bool(model_config["learn_initial_state"]),
                initial_magnitude=float(model_config["initial_magnitude"]),
            ).to(dtype=dtype)
            group = "augl2o"
        load_checkpoint(path, model=model, map_location="cpu")
        model.eval()
        models[group].append(model)
        scales[group].append(OptimizerFeatureScales.from_dict(scaling["scales"]))
    return all_paths, reference, models, scales


def _normalized(history, oracle, denominator):
    signed = (history - oracle[None]) / denominator[None]
    return signed.clamp_min(0).cpu().numpy(), int((signed < -1e-10).sum())


def _evaluate_qps(dataset, payload, problem, *, episode_count, budgets, batch_size, models, scales):
    qp_count = episode_count * dataset.control_horizon
    states = dataset.qp_states[:episode_count].reshape(qp_count, problem.state_dimension, 1)
    references = dataset.reference_states[:episode_count, None].expand(
        -1, dataset.control_horizon, -1, -1
    ).reshape_as(states)
    oracle = dataset.optimal_objectives[:episode_count].reshape(-1)
    denominator = payload["tensors"]["initial_objective_gaps"][:episode_count].reshape(-1)
    if not torch.all(denominator > 0):
        raise ValueError("All QP initial objective gaps must be positive.")
    budget_indices = torch.tensor(budgets, dtype=torch.long)
    arrays = {
        "pgd": np.empty((len(budgets), qp_count)),
        "ours": np.empty((len(SEEDS), len(budgets), qp_count)),
        "augl2o": np.empty((len(SEEDS), len(budgets), qp_count)),
        "lgl2o": np.empty((len(SEEDS), len(budgets), qp_count)),
        "lgl2o_selected": np.empty((len(SEEDS), budgets[-1], qp_count), dtype=bool),
    }
    negative = {method: 0 for method in METHODS}
    with torch.no_grad():
        for start in range(0, qp_count, batch_size):
            stop = min(start + batch_size, qp_count)
            batch = MPCBatch(problem, states[start:stop], references[start:stop])
            target = oracle[start:stop]
            initial_gap = denominator[start:stop]
            baseline = rollout_augmented_pgd(batch, horizon=budgets[-1])
            arrays["pgd"][:, start:stop], count = _normalized(
                baseline.objective_history[budget_indices], target, initial_gap
            )
            negative["pgd"] += count
            for seed_index in range(len(SEEDS)):
                for method in ("ours", "augl2o"):
                    result = rollout_augmented_pgd(
                        batch, horizon=budgets[-1],
                        model=models[method][seed_index],
                        normalize_features=False,
                        feature_scales=scales[method][seed_index],
                    )
                    arrays[method][seed_index, :, start:stop], count = _normalized(
                        result.objective_history[budget_indices], target, initial_gap
                    )
                    negative[method] += count
                guarded = rollout_mpc_lgl2o(
                    batch, horizon=budgets[-1], model=models["augl2o"][seed_index],
                    normalize_features=False,
                    feature_scales=scales["augl2o"][seed_index],
                )
                arrays["lgl2o"][seed_index, :, start:stop], count = _normalized(
                    guarded.objective_history[budget_indices], target, initial_gap
                )
                arrays["lgl2o_selected"][seed_index, :, start:stop] = (
                    guarded.learned_selected_history.cpu().numpy()
                )
                negative["lgl2o"] += count
            print(f"QP validation: {stop}/{qp_count}", flush=True)
    return arrays, negative


def _plot_qps(arrays, budgets, path):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    floor = 1e-10
    for method in METHODS:
        values = arrays[method]
        mean = values.mean(axis=-1) if method == "pgd" else values.mean(axis=(-1, 0))
        ax.semilogy(budgets, np.maximum(mean, floor), "o-", color=COLORS[method],
                    label=LABELS[method], linewidth=2)
    ax.set_xlim(0, min(200, max(budgets)))
    ax.set_xlabel("Iteration count")
    ax.set_ylabel("Mean normalized QP objective gap")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_closed(arrays, budgets, path, *, log_y=False, positive_budgets_only=False):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    denominator = arrays["osqp_cost"].mean()
    shown = budgets > 0 if positive_budgets_only else np.ones_like(budgets, dtype=bool)
    if not shown.any():
        raise ValueError("No positive iteration budgets available for the zoomed plot.")
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for method in METHODS:
        values = arrays[f"{method}_cost"]
        mean = values.mean(axis=-1) if method == "pgd" else values.mean(axis=(-1, 0))
        ax.plot(budgets[shown], mean[shown] / denominator, "o-", color=COLORS[method],
                label=LABELS[method], linewidth=2)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.axvline(50, color="black", linestyle="--", linewidth=1, zorder=1)
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.99)
    ax.set_xlim(float(budgets[shown][0]), min(200, max(budgets)))
    ax.set_xlabel("Iteration count per MPC step")
    ax.set_ylabel("Mean normalized closed-loop cost")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_closed_excess(arrays, budgets, path):
    """Expose small near-OSQP differences without the shared zero-budget spike."""

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    denominator = arrays["osqp_cost"].mean()
    shown = budgets > 0
    if not shown.any():
        raise ValueError("An excess-cost plot requires a positive budget.")
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for method in METHODS:
        values = arrays[f"{method}_cost"]
        mean = values.mean(axis=-1) if method == "pgd" else values.mean(axis=(-1, 0))
        excess = mean[shown] / denominator - 1.0
        if np.any(excess <= 0):
            raise ValueError("The log excess-cost plot requires positive excess costs.")
        ax.semilogy(budgets[shown], excess, "o-", color=COLORS[method],
                    label=LABELS[method], linewidth=2)
    ax.set_xlim(float(budgets[shown][0]), min(200, max(budgets)))
    ax.set_xlabel("Iteration count per MPC step")
    ax.set_ylabel(r"Mean relative cost excess, $C/C_{\mathrm{OSQP}}-1$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _evaluate_closed(dataset, payload, problem, *, episode_count, control_horizon,
                     budgets, models, scales, output_dir, resume):
    tensors = payload["tensors"]
    initial_states = tensors["initial_states"][:episode_count]
    references = tensors["reference_states"][:episode_count]
    disturbances = tensors["disturbances"][:episode_count, :control_horizon]
    if control_horizon == dataset.control_horizon:
        osqp_cost = tensors["total_closed_loop_costs"][:episode_count].numpy()
    else:
        with torch.no_grad():
            osqp_cost = simulate_mpc_closed_loop(
                problem, initial_state=initial_states, reference_state=references,
                disturbances=disturbances, optimization_budget=None, solver="osqp",
            ).total_cost.numpy()
    shape = (len(budgets), episode_count)
    arrays = {
        "osqp_cost": osqp_cost,
        "pgd_cost": np.full(shape, np.nan),
        "pgd_solver_seconds": np.full((*shape, control_horizon), np.nan),
        "pgd_violation": np.full(shape, np.nan),
        "completed": np.zeros(shape, dtype=bool),
    }
    for method in ("ours", "augl2o", "lgl2o"):
        arrays[f"{method}_cost"] = np.full((len(SEEDS), *shape), np.nan)
        arrays[f"{method}_solver_seconds"] = np.full((len(SEEDS), *shape, control_horizon), np.nan)
        arrays[f"{method}_violation"] = np.full((len(SEEDS), *shape), np.nan)
    progress_path = output_dir / "closed_loop_progress.npz"
    if resume and progress_path.exists():
        with np.load(progress_path) as saved:
            for key in arrays:
                if saved[key].shape != arrays[key].shape:
                    raise ValueError(f"Saved closed-loop {key} shape differs.")
                if key == "osqp_cost" and not np.array_equal(saved[key], arrays[key]):
                    raise ValueError("Saved OSQP costs differ from the requested episodes.")
                arrays[key][...] = saved[key]
    else:
        _save_progress(progress_path, **arrays)
    methods = [("pgd", None)] + [
        (method, seed_index)
        for method in ("ours", "augl2o", "lgl2o")
        for seed_index in range(len(SEEDS))
    ]
    with torch.no_grad():
        for budget_index, budget in enumerate(budgets):
            for episode_index in range(episode_count):
                if arrays["completed"][budget_index, episode_index]:
                    continue
                # Rotate execution order while retaining identical episode inputs.
                order = [methods[(episode_index + offset) % len(methods)] for offset in range(len(methods))]
                for method, seed_index in order:
                    online_method = "pgd" if method == "pgd" else (
                        "lgl2o" if method == "lgl2o" else "learned"
                    )
                    group = "augl2o" if method == "lgl2o" else method
                    result = run_timed_mpc_episode(
                        problem, initial_state=initial_states[episode_index],
                        reference_state=references[episode_index],
                        disturbances=disturbances[episode_index],
                        method=online_method, iterations=budget,
                        model=None if seed_index is None else models[group][seed_index],
                        feature_scales=None if seed_index is None else scales[group][seed_index],
                    )
                    prefix = method
                    if seed_index is None:
                        arrays[f"{prefix}_cost"][budget_index, episode_index] = result.total_cost
                        arrays[f"{prefix}_solver_seconds"][budget_index, episode_index] = result.solver_seconds.numpy()
                        arrays[f"{prefix}_violation"][budget_index, episode_index] = result.maximum_input_violation
                    else:
                        arrays[f"{prefix}_cost"][seed_index, budget_index, episode_index] = result.total_cost
                        arrays[f"{prefix}_solver_seconds"][seed_index, budget_index, episode_index] = result.solver_seconds.numpy()
                        arrays[f"{prefix}_violation"][seed_index, budget_index, episode_index] = result.maximum_input_violation
                arrays["completed"][budget_index, episode_index] = True
                _save_progress(progress_path, **arrays)
                if (episode_index + 1) % 8 == 0 or episode_index + 1 == episode_count:
                    print(f"Closed loop, budget {budget}: {episode_index + 1}/{episode_count} episodes", flush=True)
    for key, array in arrays.items():
        if key != "completed" and not np.isfinite(array).all():
            raise RuntimeError(f"Nonfinite or missing closed-loop result in {key}.")
    return arrays


def run_evaluation(args):
    if args.episodes is not None and args.episodes <= 0:
        raise ValueError("episodes must be positive.")
    if args.control_horizon is not None and args.control_horizon <= 0:
        raise ValueError("control-horizon must be positive.")
    if args.batch_size <= 0 or args.threads <= 0:
        raise ValueError("batch-size and threads must be positive.")
    qp_budgets = tuple(args.qp_budgets)
    closed_budgets = tuple(args.closed_loop_budgets)
    if qp_budgets[0] != 0 or qp_budgets[-1] <= 0 or any(b <= a for a, b in zip(qp_budgets, qp_budgets[1:])):
        raise ValueError("QP budgets must start at zero and strictly increase.")
    if closed_budgets[0] != 0 or any(b <= a for a, b in zip(closed_budgets, closed_budgets[1:])):
        raise ValueError("Closed-loop budgets must start at zero and strictly increase.")
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    try:
        paths, config, models, scales = _load_models(args)
        problem = build_quadcopter_mpc_benchmark(
            horizon=int(config["task"]["prediction_horizon"]), dtype=torch.float64
        ).problem
        if problem.control_dimension != 4 * int(config["task"]["prediction_horizon"]):
            raise ValueError("Unexpected control dimension for saved quadcopter model.")
        dataset_path = Path(config["task"]["dataset_dir"]) / f"{args.split}.pt"
        dataset, payload = load_rollout_dataset(dataset_path, problem=problem)
        episode_count = dataset.episode_count if args.episodes is None else args.episodes
        control_horizon = dataset.control_horizon if args.control_horizon is None else args.control_horizon
        if episode_count > dataset.episode_count or control_horizon > dataset.control_horizon:
            raise ValueError("Requested episodes or control horizon exceed the saved split.")
        manifest = {
            "split": args.split,
            "dataset_path": str(dataset_path),
            "dataset_sha256": _sha256(dataset_path),
            "checkpoints": [{"path": str(path), "sha256": _sha256(path)} for path in paths],
            "episodes": episode_count,
            "control_horizon": control_horizon,
            "qp_budgets": list(qp_budgets),
            "closed_loop_budgets": list(closed_budgets),
            "threads": args.threads,
            "cold_start": True,
            "paired_initial_states_references_disturbances": True,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "run_manifest.json"
        if args.resume:
            with manifest_path.open(encoding="utf-8") as stream:
                if json.load(stream) != manifest:
                    raise ValueError("Saved manifest differs; use a new output directory.")
        else:
            with manifest_path.open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream, indent=2, sort_keys=True)
                stream.write("\n")

        summary_path = args.output_dir / "summary.json"
        if args.resume and summary_path.exists():
            with summary_path.open(encoding="utf-8") as stream:
                summary = json.load(stream)
            if summary.get("manifest") != manifest:
                raise ValueError("Saved summary manifest differs.")
        else:
            summary = {"manifest": manifest}
        if args.mode in {"qp", "both"}:
            qp_path = args.output_dir / "qp_raw_metrics.npz"
            if args.resume and qp_path.exists():
                with np.load(qp_path) as saved:
                    qp_arrays = {key: saved[key] for key in saved.files}
                negative = summary.get("qp", {}).get("negative_gap_count_below_tolerance")
            else:
                qp_arrays, negative = _evaluate_qps(
                    dataset, payload, problem, episode_count=episode_count,
                    budgets=qp_budgets, batch_size=args.batch_size,
                    models=models, scales=scales,
                )
                np.savez_compressed(qp_path, budgets=np.asarray(qp_budgets), **qp_arrays)
            _plot_qps(qp_arrays, np.asarray(qp_budgets), args.output_dir / "qp_normalized_gap_vs_iterations.png")
            summary["qp"] = {
                "negative_gap_count_below_tolerance": negative,
                "lgl2o_learned_selection_fraction_by_seed": (
                    qp_arrays["lgl2o_selected"].mean(axis=(1, 2)).tolist()
                ),
                "mean_normalized_gap_by_budget": {
                    method: (
                        qp_arrays[method].mean(axis=-1).tolist() if method == "pgd"
                        else qp_arrays[method].mean(axis=(0, 2)).tolist()
                    ) for method in METHODS
                },
            }
        if args.mode in {"closed-loop", "both"}:
            closed_arrays = _evaluate_closed(
                dataset, payload, problem, episode_count=episode_count,
                control_horizon=control_horizon, budgets=closed_budgets,
                models=models, scales=scales, output_dir=args.output_dir,
                resume=args.resume,
            )
            np.savez_compressed(args.output_dir / "closed_loop_raw_metrics.npz",
                                budgets=np.asarray(closed_budgets), **closed_arrays)
            _plot_closed(closed_arrays, np.asarray(closed_budgets),
                         args.output_dir / "closed_loop_cost_vs_iterations.png")
            _plot_closed(closed_arrays, np.asarray(closed_budgets),
                         args.output_dir / "closed_loop_cost_vs_iterations_positive.png",
                         positive_budgets_only=True)
            _plot_closed(closed_arrays, np.asarray(closed_budgets),
                         args.output_dir / "closed_loop_cost_vs_iterations_logy.png",
                         log_y=True)
            _plot_closed(closed_arrays, np.asarray(closed_budgets),
                         args.output_dir / "closed_loop_cost_vs_iterations_logy_positive.png",
                         log_y=True, positive_budgets_only=True)
            _plot_closed_excess(closed_arrays, np.asarray(closed_budgets),
                                args.output_dir / "closed_loop_excess_cost_logy.png")
            reference_mean = float(closed_arrays["osqp_cost"].mean())
            summary["closed_loop"] = {
                "osqp_mean_cost": reference_mean,
                "mean_cost_over_osqp_by_budget": {
                    method: (
                        closed_arrays[f"{method}_cost"].mean(axis=-1).tolist()
                        if method == "pgd" else
                        closed_arrays[f"{method}_cost"].mean(axis=(0, 2)).tolist()
                    ) for method in METHODS
                },
                "maximum_input_violation": float(max(
                    closed_arrays[f"{method}_violation"].max() for method in METHODS
                )),
            }
            for method in METHODS:
                summary["closed_loop"]["mean_cost_over_osqp_by_budget"][method] = (
                    np.asarray(summary["closed_loop"]["mean_cost_over_osqp_by_budget"][method])
                    / reference_mean
                ).tolist()
        with summary_path.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
            stream.write("\n")
        return args.output_dir, summary
    finally:
        torch.set_num_threads(previous_threads)


def main():
    args = parse_args()
    if args.plot_only:
        with np.load(args.output_dir / "closed_loop_raw_metrics.npz") as saved:
            arrays = {key: saved[key] for key in saved.files}
        budgets = arrays["budgets"]
        _plot_closed(arrays, budgets, args.output_dir / "closed_loop_cost_vs_iterations_positive.png",
                     positive_budgets_only=True)
        _plot_closed(arrays, budgets, args.output_dir / "closed_loop_cost_vs_iterations_logy.png",
                     log_y=True)
        _plot_closed(arrays, budgets, args.output_dir / "closed_loop_cost_vs_iterations_logy_positive.png",
                     log_y=True, positive_budgets_only=True)
        _plot_closed_excess(arrays, budgets, args.output_dir / "closed_loop_excess_cost_logy.png")
        print(f"Saved positive-budget closed-loop figures to {args.output_dir}")
        return
    output_dir, summary = run_evaluation(args)
    print(f"Saved paired {summary['manifest']['split']} comparison to {output_dir}")


if __name__ == "__main__":
    main()

"""Compare PGD and learned PGD on identical held-out rollout QPs.

This is an open-loop QP diagnostic, complementary to the paired closed-loop
evaluation. It does not rerun MPC trajectories or train any checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

from experiments.mpc.evaluate_quadcopter_closed_loop import _build_model, parse_budgets
from experiments.mpc.evaluate_quadcopter_test_closed_loop_runtime import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_OUTPUT_DIR as CLOSED_LOOP_OUTPUT_DIR,
    _sha256,
)
from l2o.models import OptimizerFeatureScales
from l2o.rollouts import rollout_augmented_pgd
from l2o.tasks import MPCBatch, build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DEFAULT_OUTPUT_DIR = CLOSED_LOOP_OUTPUT_DIR.parent / "test_qp_gap_pgd_vs_learned"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 1, 2, 5, 10, 20, 50, 100, 200),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Redraw the objective-gap figure from saved raw metrics.",
    )
    return parser.parse_args()


def evaluate_qp_gaps(
    *,
    batch: MPCBatch,
    oracle_objectives: torch.Tensor,
    initial_gaps: torch.Tensor,
    models: list[torch.nn.Module],
    feature_scales: list[OptimizerFeatureScales],
    budgets: tuple[int, ...],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return [budget, QP] and [seed, budget, QP] normalized gaps."""

    if not budgets or budgets[0] != 0 or any(
        later <= earlier for earlier, later in zip(budgets, budgets[1:])
    ):
        raise ValueError("budgets must start at zero and be strictly increasing.")
    if batch_size <= 0 or len(models) != len(feature_scales) or not models:
        raise ValueError("Use a positive batch size and at least one model/scale pair.")
    if oracle_objectives.shape != (batch.batch_size,) or initial_gaps.shape != (batch.batch_size,):
        raise ValueError("Oracle objectives and initial gaps must have one value per QP.")
    if torch.any(initial_gaps <= 0):
        raise ValueError("Initial objective gaps must be strictly positive.")

    pgd_gaps = np.empty((len(budgets), batch.batch_size), dtype=np.float64)
    learned_gaps = np.empty((len(models), len(budgets), batch.batch_size), dtype=np.float64)
    negative_counts = {"pgd": 0, "learned": 0}
    budget_indices = torch.tensor(budgets, dtype=torch.long)

    with torch.no_grad():
        for start in range(0, batch.batch_size, batch_size):
            stop = min(start + batch_size, batch.batch_size)
            chunk = MPCBatch(
                batch.problem,
                batch.initial_state[start:stop],
                batch.reference_state[start:stop],
            )
            oracle = oracle_objectives[start:stop][None]
            denominator = initial_gaps[start:stop][None]

            def normalized_history(model=None, scales=None) -> tuple[np.ndarray, int]:
                result = rollout_augmented_pgd(
                    chunk,
                    horizon=budgets[-1],
                    model=model,
                    normalize_features=False,
                    feature_scales=scales,
                )
                signed = (result.objective_history[budget_indices] - oracle) / denominator
                negative_count = int((signed < -1e-10).sum())
                return signed.clamp_min(0).cpu().numpy(), negative_count

            pgd_gaps[:, start:stop], count = normalized_history()
            negative_counts["pgd"] += count
            for seed_index, (model, scales) in enumerate(zip(models, feature_scales, strict=True)):
                learned_gaps[seed_index, :, start:stop], count = normalized_history(model, scales)
                negative_counts["learned"] += count
            print(f"Evaluated {stop}/{batch.batch_size} held-out QPs", flush=True)

    return pgd_gaps, learned_gaps, negative_counts


def plot_gaps(
    budgets: np.ndarray,
    pgd_gaps: np.ndarray,
    learned_gaps: np.ndarray,
    *,
    path: Path,
    xlim: tuple[float, float] | None = None,
) -> None:
    pgd_mean = pgd_gaps.mean(axis=1)
    learned_means = learned_gaps.mean(axis=2)
    learned_mean = learned_means.mean(axis=0)
    floor = np.finfo(np.float64).tiny
    figure, axis = plt.subplots(figsize=(6.2, 3.5))
    axis.semilogy(budgets, np.maximum(pgd_mean, floor), "o-", color="tab:blue", label="PGD")
    if learned_means.shape[0] > 1:
        axis.fill_between(
            budgets,
            np.maximum(learned_means.min(axis=0), floor),
            np.maximum(learned_means.max(axis=0), floor),
            color="tab:green",
            alpha=0.15,
            linewidth=0,
        )
    axis.semilogy(
        budgets,
        np.maximum(learned_mean, floor),
        "o-",
        color="tab:green",
        linewidth=2,
        label="Ours (augmented PGD)",
    )
    if xlim is None:
        axis.set_xlim(left=0)
    else:
        axis.set_xlim(*xlim)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.set_xlabel("Iteration count")
    axis.set_ylabel("Mean normalized QP objective gap")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_evaluation(args: argparse.Namespace) -> tuple[Path, dict]:
    if args.episodes is not None and args.episodes <= 0:
        raise ValueError("episodes must be positive.")
    if args.batch_size <= 0 or args.threads <= 0:
        raise ValueError("batch-size and threads must be positive.")
    if len(set(args.checkpoints)) != len(args.checkpoints) or not args.checkpoints:
        raise ValueError("Use at least one distinct checkpoint.")
    budgets = tuple(args.budgets)
    if not budgets or budgets[0] != 0 or any(
        later <= earlier for earlier, later in zip(budgets, budgets[1:])
    ):
        raise ValueError("budgets must start at zero and be strictly increasing.")
    if budgets[-1] <= 0:
        raise ValueError("At least one positive iteration budget is required.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    torch.set_num_threads(args.threads)
    checkpoints = [load_checkpoint(path, map_location="cpu") for path in args.checkpoints]
    configs = [checkpoint["experiment_config"] for checkpoint in checkpoints]
    first_task = configs[0]["task"]
    horizon = int(first_task["prediction_horizon"])
    dataset_dir = args.dataset_dir or Path(first_task["dataset_dir"])
    for config in configs[1:]:
        task = config["task"]
        if int(task["prediction_horizon"]) != horizon or Path(task["dataset_dir"]) != Path(first_task["dataset_dir"]):
            raise ValueError("All checkpoints must use the same MPC task and dataset.")
    problem = build_quadcopter_mpc_benchmark(horizon=horizon, dtype=torch.float64).problem
    dataset_path = dataset_dir / f"{args.split}.pt"
    dataset, payload = load_rollout_dataset(dataset_path, problem=problem)
    episode_count = dataset.episode_count if args.episodes is None else args.episodes
    if episode_count > dataset.episode_count:
        raise ValueError("episodes exceeds the saved split size.")
    qp_count = episode_count * dataset.control_horizon
    qp_states = dataset.qp_states[:episode_count].reshape(qp_count, problem.state_dimension, 1)
    references = dataset.reference_states[:episode_count, None].expand(
        -1, dataset.control_horizon, -1, -1
    ).reshape_as(qp_states)
    batch = MPCBatch(problem, qp_states, references)
    oracle_objectives = dataset.optimal_objectives[:episode_count].reshape(-1)
    initial_gaps = payload["tensors"]["initial_objective_gaps"][:episode_count].reshape(-1).to(torch.float64)

    models = []
    scales = []
    for path, checkpoint, config in zip(args.checkpoints, checkpoints, configs, strict=True):
        scaling = config.get("feature_scaling")
        if not isinstance(scaling, dict) or scaling.get("mode") != "fixed_training_quantile":
            raise ValueError(f"Checkpoint lacks fixed training feature scales: {path}")
        model = _build_model(checkpoint, problem.control_dimension)
        load_checkpoint(path, model=model, map_location="cpu")
        model.eval()
        models.append(model)
        scales.append(OptimizerFeatureScales.from_dict(scaling["scales"]))

    pgd_gaps, learned_gaps, negative_counts = evaluate_qp_gaps(
        batch=batch,
        oracle_objectives=oracle_objectives,
        initial_gaps=initial_gaps,
        models=models,
        feature_scales=scales,
        budgets=budgets,
        batch_size=args.batch_size,
    )
    rows = []
    for index, budget in enumerate(budgets):
        learned_means = learned_gaps[:, index].mean(axis=1)
        rows.append({
            "iterations": budget,
            "pgd_mean_normalized_gap": float(pgd_gaps[index].mean()),
            "pgd_median_normalized_gap": float(np.median(pgd_gaps[index])),
            "learned_mean_normalized_gap": float(learned_means.mean()),
            "learned_mean_normalized_gap_by_seed": learned_means.tolist(),
            "learned_median_normalized_gap_by_seed": np.median(learned_gaps[:, index], axis=1).tolist(),
            "learned_beats_pgd_fraction_by_seed": (
                (learned_gaps[:, index] < pgd_gaps[index]).mean(axis=1).tolist()
            ),
        })
    summary = {
        "split": args.split,
        "episodes": episode_count,
        "qps": qp_count,
        "qp_source": "saved high-accuracy OSQP closed-loop rollouts",
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "checkpoints": [
            {"path": str(path), "sha256": _sha256(path)} for path in args.checkpoints
        ],
        "normalization": "max(0, (f(U_k)-f_OSQP)/(f(U_0)-f_OSQP)); the same cold-started QP is used for every method",
        "threads": args.threads,
        "batch_size": args.batch_size,
        "negative_gap_count_below_tolerance": negative_counts,
        "results_by_budget": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "raw_metrics.npz",
        budgets=np.asarray(budgets),
        pgd_normalized_gap=pgd_gaps,
        learned_normalized_gap=learned_gaps,
    )
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_gaps(
        np.asarray(budgets), pgd_gaps, learned_gaps,
        path=args.output_dir / "qp_normalized_gap_vs_iterations.png",
    )
    return args.output_dir, summary


def main() -> None:
    args = parse_args()
    if args.plot_only:
        with np.load(args.output_dir / "raw_metrics.npz") as saved:
            plot_gaps(
                saved["budgets"], saved["pgd_normalized_gap"],
                saved["learned_normalized_gap"],
                path=args.output_dir / "qp_normalized_gap_vs_iterations.png",
            )
        print(f"Redrew objective-gap plot in {args.output_dir}")
        return
    output_dir, summary = run_evaluation(args)
    print("Iterations | PGD mean gap | Learned mean gap")
    for row in summary["results_by_budget"]:
        print(f"{row['iterations']:10d} | {row['pgd_mean_normalized_gap']:12.5g} | {row['learned_mean_normalized_gap']:16.5g}")
    print(f"Saved objective-gap data and plot to {output_dir}")


if __name__ == "__main__":
    main()

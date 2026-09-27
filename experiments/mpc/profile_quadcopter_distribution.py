"""Profile PGD and FISTA over fixed quadcopter task distributions."""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
import numpy as np
import torch

from experiments.mpc.evaluate_closed_loop import parse_budgets
from l2o.baselines import solve_mpc_batch_with_osqp
from l2o.reproducibility import make_generator
from l2o.rollouts import rollout_augmented_pgd, rollout_fista
from l2o.tasks import (
    MPCBatch,
    QuadcopterTaskDistribution,
    build_quadcopter_mpc_benchmark,
    generate_quadcopter_mpc_batch,
)


DEFAULT_SPLIT_SEEDS = {
    "train": 71_001,
    "validation": 72_001,
    "test": 73_001,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mpc_quadcopter/distribution_profile"),
    )
    parser.add_argument("--prediction-horizon", type=int, default=10)
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--validation-size", type=int, default=128)
    parser.add_argument("--test-size", type=int, default=128)
    parser.add_argument("--train-spread", type=float, default=1.0)
    parser.add_argument("--validation-spread", type=float, default=1.0)
    parser.add_argument("--test-spread", type=float, default=1.0)
    parser.add_argument(
        "--evaluation-split",
        choices=("train", "validation", "test"),
        default="validation",
        help="Defaults to validation so the test split remains untouched.",
    )
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 1, 2, 5, 10, 20, 50, 100, 200),
    )
    return parser.parse_args()


def build_task_splits(
    *,
    prediction_horizon: int,
    sizes: dict[str, int],
    spreads: dict[str, float],
    seeds: dict[str, int] | None = None,
) -> tuple[dict[str, MPCBatch], QuadcopterTaskDistribution]:
    """Construct fixed splits from independent, explicitly seeded streams."""

    if prediction_horizon <= 0:
        raise ValueError("prediction_horizon must be positive.")
    if set(sizes) != {"train", "validation", "test"}:
        raise ValueError("sizes must define train, validation, and test.")
    if set(spreads) != {"train", "validation", "test"}:
        raise ValueError("spreads must define train, validation, and test.")
    if any(size <= 0 for size in sizes.values()):
        raise ValueError("All split sizes must be positive.")
    if any(spread <= 0 for spread in spreads.values()):
        raise ValueError("All split spreads must be positive.")
    split_seeds = DEFAULT_SPLIT_SEEDS if seeds is None else seeds
    if set(split_seeds) != {"train", "validation", "test"}:
        raise ValueError("seeds must define train, validation, and test.")

    benchmark = build_quadcopter_mpc_benchmark(
        horizon=prediction_horizon,
        dtype=torch.float64,
    )
    distribution = QuadcopterTaskDistribution()
    batches = {
        split: generate_quadcopter_mpc_batch(
            benchmark,
            batch_size=sizes[split],
            spread=spreads[split],
            generator=make_generator(split_seeds[split]),
            distribution=distribution,
        )
        for split in ("train", "validation", "test")
    }
    return batches, distribution


def evaluate_budget_profile(
    batch: MPCBatch,
    budgets: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """Evaluate equal PGD/FISTA budgets relative to per-task OSQP optima."""

    if not budgets or any(budget < 0 for budget in budgets):
        raise ValueError("budgets must be nonempty and nonnegative.")
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("budgets must be sorted and unique.")
    maximum_budget = budgets[-1]
    if maximum_budget <= 0:
        raise ValueError("At least one positive budget is required.")
    with torch.no_grad():
        pgd = rollout_augmented_pgd(batch, horizon=maximum_budget)
        fista = rollout_fista(batch, horizon=maximum_budget)
        osqp_result = solve_mpc_batch_with_osqp(batch)

    indices = torch.tensor(budgets, dtype=torch.long)
    pgd_objective = pgd.objective_history.index_select(0, indices)
    fista_objective = fista.objective_history.index_select(0, indices)
    optimum = osqp_result.objective
    initial_gap = pgd.objective_history[0] - optimum
    tolerance = 100.0 * torch.finfo(initial_gap.dtype).eps
    if torch.any(initial_gap <= tolerance):
        raise RuntimeError(
            "At least one sampled task has no reliable initial objective gap."
        )
    pgd_normalized_gap = ((pgd_objective - optimum) / initial_gap).clamp_min(0)
    fista_normalized_gap = (
        (fista_objective - optimum) / initial_gap
    ).clamp_min(0)
    return {
        "budgets": np.asarray(budgets, dtype=np.int64),
        "osqp_objective": optimum.cpu().numpy(),
        "osqp_projected_gradient_residual": (
            osqp_result.projected_gradient_residual.cpu().numpy()
        ),
        "pgd_objective": pgd_objective.cpu().numpy(),
        "fista_objective": fista_objective.cpu().numpy(),
        "pgd_normalized_objective_gap": pgd_normalized_gap.cpu().numpy(),
        "fista_normalized_objective_gap": fista_normalized_gap.cpu().numpy(),
        "pgd_projected_gradient_residual": (
            pgd.projected_gradient_residual_history.index_select(0, indices)
            .cpu()
            .numpy()
        ),
        "fista_projected_gradient_residual": (
            fista.projected_gradient_residual_history.index_select(0, indices)
            .cpu()
            .numpy()
        ),
        "pgd_maximum_violation": (
            pgd.maximum_violation_history.index_select(0, indices).cpu().numpy()
        ),
        "fista_maximum_violation": (
            fista.maximum_violation_history.index_select(0, indices)
            .cpu()
            .numpy()
        ),
    }


def summarize_profile(arrays: dict[str, np.ndarray]) -> dict:
    budgets = arrays["budgets"]
    rows = []
    for index, budget in enumerate(budgets):
        row = {"optimization_budget": int(budget)}
        for method in ("pgd", "fista"):
            gap = arrays[f"{method}_normalized_objective_gap"][index]
            residual = arrays[f"{method}_projected_gradient_residual"][index]
            row.update(
                {
                    f"{method}_mean_normalized_gap": float(gap.mean()),
                    f"{method}_median_normalized_gap": float(np.median(gap)),
                    f"{method}_gap_quantile_10": float(np.quantile(gap, 0.1)),
                    f"{method}_gap_quantile_90": float(np.quantile(gap, 0.9)),
                    f"{method}_mean_projected_gradient_residual": float(
                        residual.mean()
                    ),
                    f"{method}_median_projected_gradient_residual": float(
                        np.median(residual)
                    ),
                    f"{method}_fraction_gap_below_1e-2": float(
                        np.mean(gap <= 1e-2)
                    ),
                    f"{method}_fraction_gap_below_1e-3": float(
                        np.mean(gap <= 1e-3)
                    ),
                    f"{method}_maximum_constraint_violation": float(
                        arrays[f"{method}_maximum_violation"][index].max()
                    ),
                }
            )
        rows.append(row)
    return {
        "number_of_tasks": int(arrays["osqp_objective"].size),
        "results_by_budget": rows,
        "osqp_maximum_projected_gradient_residual": float(
            arrays["osqp_projected_gradient_residual"].max()
        ),
    }


def plot_budget_profile(
    arrays: dict[str, np.ndarray],
    *,
    split: str,
    spread: float,
    path: Path,
) -> None:
    budgets = arrays["budgets"]
    epsilon = np.finfo(np.float64).tiny
    figure, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    for method, label, color in (
        ("pgd", "PGD", "#1f77b4"),
        ("fista", "FISTA", "#2ca02c"),
    ):
        gap = arrays[f"{method}_normalized_objective_gap"]
        median_gap = np.maximum(np.median(gap, axis=1), epsilon)
        mean_gap = np.maximum(gap.mean(axis=1), epsilon)
        lower_gap = np.maximum(np.quantile(gap, 0.1, axis=1), epsilon)
        upper_gap = np.maximum(np.quantile(gap, 0.9, axis=1), epsilon)
        axes[0].semilogy(
            budgets,
            median_gap,
            marker="o",
            color=color,
            label=f"{label} median",
        )
        axes[0].semilogy(
            budgets,
            mean_gap,
            linestyle="--",
            color=color,
            alpha=0.85,
            label=f"{label} mean",
        )
        axes[0].fill_between(
            budgets,
            lower_gap,
            upper_gap,
            color=color,
            alpha=0.16,
        )

        residual = arrays[f"{method}_projected_gradient_residual"]
        median_residual = np.maximum(np.median(residual, axis=1), epsilon)
        lower_residual = np.maximum(
            np.quantile(residual, 0.1, axis=1), epsilon
        )
        upper_residual = np.maximum(
            np.quantile(residual, 0.9, axis=1), epsilon
        )
        axes[1].semilogy(
            budgets,
            median_residual,
            marker="o",
            color=color,
            label=label,
        )
        axes[1].fill_between(
            budgets,
            lower_residual,
            upper_residual,
            color=color,
            alpha=0.16,
        )

        for threshold, linestyle in ((1e-2, "-"), (1e-3, "--")):
            success = np.mean(gap <= threshold, axis=1)
            axes[2].plot(
                budgets,
                success,
                marker="o",
                linestyle=linestyle,
                color=color,
                label=f"{label}: gap ≤ {threshold:.0e}",
            )

    axes[0].set_xlabel("Optimization iterations")
    axes[0].set_ylabel("Normalized objective gap to OSQP")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Optimization iterations")
    axes[1].set_ylabel("Projected-gradient residual")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend()
    axes[2].set_xlabel("Optimization iterations")
    axes[2].set_ylabel("Fraction of tasks solved")
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=8)
    figure.suptitle(
        f"Quadcopter {split} profile: {arrays['osqp_objective'].size} tasks, "
        f"spread={spread:g}"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_task_splits(path: Path, batches: dict[str, MPCBatch]) -> None:
    arrays = {}
    for split, batch in batches.items():
        arrays[f"{split}_initial_state"] = batch.initial_state.cpu().numpy()
        arrays[f"{split}_reference_state"] = (
            batch.effective_reference_state.cpu().numpy()
        )
    np.savez_compressed(path, **arrays)


def run_profile(
    *,
    output_dir: Path,
    prediction_horizon: int,
    sizes: dict[str, int],
    spreads: dict[str, float],
    evaluation_split: str,
    budgets: tuple[int, ...],
    seeds: dict[str, int] | None = None,
) -> dict:
    if evaluation_split not in {"train", "validation", "test"}:
        raise ValueError("evaluation_split must be train, validation, or test.")
    split_seeds = DEFAULT_SPLIT_SEEDS if seeds is None else seeds
    batches, distribution = build_task_splits(
        prediction_horizon=prediction_horizon,
        sizes=sizes,
        spreads=spreads,
        seeds=split_seeds,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    task_path = output_dir / "task_splits.npz"
    save_task_splits(task_path, batches)

    arrays = evaluate_budget_profile(batches[evaluation_split], budgets)
    raw_path = output_dir / f"{evaluation_split}_budget_profile.npz"
    np.savez_compressed(raw_path, **arrays)
    summary = summarize_profile(arrays)
    summary.update(
        {
            "evaluation_split": evaluation_split,
            "prediction_horizon": prediction_horizon,
            "split_sizes": sizes,
            "split_spreads": spreads,
            "split_seeds": split_seeds,
            "base_distribution": asdict(distribution),
            "test_split_used_for_model_selection": evaluation_split == "test",
        }
    )
    summary_path = output_dir / f"{evaluation_split}_summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_path = output_dir / f"{evaluation_split}_budget_profile.png"
    plot_budget_profile(
        arrays,
        split=evaluation_split,
        spread=spreads[evaluation_split],
        path=plot_path,
    )
    summary["task_path"] = str(task_path)
    summary["raw_path"] = str(raw_path)
    summary["summary_path"] = str(summary_path)
    summary["plot_path"] = str(plot_path)
    return summary


def main() -> None:
    args = parse_args()
    sizes = {
        "train": args.train_size,
        "validation": args.validation_size,
        "test": args.test_size,
    }
    spreads = {
        "train": args.train_spread,
        "validation": args.validation_spread,
        "test": args.test_spread,
    }
    summary = run_profile(
        output_dir=args.output_dir,
        prediction_horizon=args.prediction_horizon,
        sizes=sizes,
        spreads=spreads,
        evaluation_split=args.evaluation_split,
        budgets=args.budgets,
    )
    print(
        "Quadcopter task-distribution profile\n"
        f"  evaluated split:       {summary['evaluation_split']}\n"
        f"  evaluated tasks:       {summary['number_of_tasks']}\n"
        f"  split sizes:           {summary['split_sizes']}\n"
        f"  split spreads:         {summary['split_spreads']}\n"
        f"  test used for tuning:  "
        f"{summary['test_split_used_for_model_selection']}"
    )
    final = summary["results_by_budget"][-1]
    print(
        f"\nAt budget {final['optimization_budget']}\n"
        f"  PGD median gap:        "
        f"{final['pgd_median_normalized_gap']:.3e}\n"
        f"  FISTA median gap:      "
        f"{final['fista_median_normalized_gap']:.3e}\n"
        f"  PGD solved at 1e-2:    "
        f"{final['pgd_fraction_gap_below_1e-2']:.1%}\n"
        f"  FISTA solved at 1e-2:  "
        f"{final['fista_fraction_gap_below_1e-2']:.1%}"
    )
    print(
        f"\nPlot:         {summary['plot_path']}\n"
        f"Tasks:        {summary['task_path']}\n"
        f"Raw values:   {summary['raw_path']}\n"
        f"Summary JSON: {summary['summary_path']}"
    )


if __name__ == "__main__":
    main()

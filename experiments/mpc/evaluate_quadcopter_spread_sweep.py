"""Evaluate one cold-start checkpoint on paired validation spread levels."""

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
import numpy as np

from experiments.mpc.evaluate_closed_loop import parse_budgets
from experiments.mpc.evaluate_quadcopter_learning import run_evaluation


DEFAULT_CHECKPOINT = Path(
    "outputs/mpc_quadcopter/cold_start_medium/seed_82001/best.pt"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/cold_start_medium/seed_82001/"
    "validation_spread_sweep"
)


def parse_spreads(value: str) -> tuple[float, ...]:
    try:
        spreads = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Spreads must be comma-separated numbers."
        ) from error
    if not spreads or any(spread <= 0 for spread in spreads):
        raise argparse.ArgumentTypeError("Spreads must be positive.")
    if len(set(spreads)) != len(spreads):
        raise argparse.ArgumentTypeError("Spreads must be unique.")
    return tuple(sorted(spreads))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--spreads",
        type=parse_spreads,
        default=(1.0, 1.5, 2.0),
    )
    parser.add_argument("--task-seed", type=int, default=76_101)
    parser.add_argument("--tasks", type=int, default=512)
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 1, 2, 5, 10, 20, 50, 100, 200),
    )
    return parser.parse_args()


def _spread_directory_name(spread: float) -> str:
    return f"spread_{spread:g}".replace(".", "p")


def plot_sweep(summaries: list[dict], path: Path) -> None:
    figure, axes = plt.subplots(
        1,
        len(summaries),
        figsize=(5.2 * len(summaries), 4.5),
        sharey=True,
        squeeze=False,
    )
    epsilon = np.finfo(np.float64).tiny
    for axis, summary in zip(axes[0], summaries, strict=True):
        rows = summary["results_by_budget"]
        budgets = np.asarray(
            [row["optimization_budget"] for row in rows],
            dtype=np.int64,
        )
        for method, label, color in (
            ("pgd", "PGD", "#1f77b4"),
            ("fista", "FISTA", "#2ca02c"),
            ("learned", "Learned PGD", "#d62728"),
        ):
            median = np.asarray(
                [
                    row[f"{method}_median_normalized_gap"]
                    for row in rows
                ],
                dtype=np.float64,
            )
            axis.semilogy(
                budgets,
                np.maximum(median, epsilon),
                marker="o",
                color=color,
                label=label,
            )
        axis.set_title(f"spread = {summary['split_spread']:g}")
        axis.set_xlabel("Optimization iterations")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)
    axes[0, 0].set_ylabel("Median normalized objective gap to OSQP")
    figure.suptitle("Paired cold-start validation spread sweep")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_sweep(
    *,
    checkpoint_path: Path,
    output_dir: Path,
    spreads: tuple[float, ...],
    task_seed: int,
    tasks: int,
    budgets: tuple[int, ...],
) -> dict:
    if tasks <= 0:
        raise ValueError("tasks must be positive.")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for spread in spreads:
        destination = output_dir / _spread_directory_name(spread)
        summaries.append(
            run_evaluation(
                checkpoint_path=checkpoint_path,
                output_dir=destination,
                evaluation_split="validation",
                budgets=budgets,
                evaluation_spread=spread,
                evaluation_task_seed=task_seed,
                evaluation_size=tasks,
            )
        )

    plot_path = output_dir / "spread_sweep.png"
    plot_sweep(summaries, plot_path)
    aggregate = {
        "checkpoint": str(checkpoint_path),
        "paired_task_seed": task_seed,
        "tasks_per_spread": tasks,
        "spreads": list(spreads),
        "budgets": list(budgets),
        "test_split_used": False,
        "results": {
            f"{summary['split_spread']:g}": summary
            for summary in summaries
        },
        "plot_path": str(plot_path),
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(aggregate, stream, indent=2, sort_keys=True)
        stream.write("\n")
    aggregate["summary_path"] = str(summary_path)
    return aggregate


def main() -> None:
    args = parse_args()
    result = run_sweep(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        spreads=args.spreads,
        task_seed=args.task_seed,
        tasks=args.tasks,
        budgets=args.budgets,
    )
    print(
        "Paired validation spread sweep\n"
        f"  task seed:        {result['paired_task_seed']}\n"
        f"  tasks per spread: {result['tasks_per_spread']}\n"
        f"  test split used:  {result['test_split_used']}"
    )
    for spread in result["spreads"]:
        summary = result["results"][f"{spread:g}"]
        row = summary["results_by_budget"][-1]
        print(
            f"\nSpread {spread:g}, budget {row['optimization_budget']}\n"
            f"  PGD median:     {row['pgd_median_normalized_gap']:.4e}\n"
            f"  FISTA median:   {row['fista_median_normalized_gap']:.4e}\n"
            f"  learned median: {row['learned_median_normalized_gap']:.4e}"
        )
    print(
        f"\nAggregate plot: {result['plot_path']}\n"
        f"Summary JSON:   {result['summary_path']}"
    )


if __name__ == "__main__":
    main()

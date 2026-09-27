"""Make publication-style figures from saved MPC evaluation results.

The left panel pools fixed OSQP-rollout QPs; the right panel shows paired
closed-loop costs. No optimizer, MPC, or training run is performed here.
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
import numpy as np
from matplotlib.ticker import MaxNLocator

from experiments.mpc.evaluate_quadcopter_test_qp_gap import plot_gaps
from experiments.mpc.plot_quadcopter_pooled_qp_gap import (
    DEFAULT_RUN_ROOT,
    DEFAULT_SEEDS,
    pool_saved_qp_gaps,
)


def load_closed_loop_summary(
    run_root: Path, seeds: tuple[int, ...], budgets: np.ndarray, *, split: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return PGD and per-seed learned cost ratios after consistency checks."""

    if split == "validation":
        summary_path = run_root / "multiseed_summary.json"
        with summary_path.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        if summary["test_split_used"] or not summary["paired_validation_episodes"]:
            raise ValueError("Expected paired, validation-only closed-loop results.")
        if summary["model_seeds"] != list(seeds):
            raise ValueError("Closed-loop and pooled-QP model seeds differ.")
        rows = summary["closed_loop_results_by_budget"]
        closed_budgets = np.array([row["optimization_budget"] for row in rows])
        if not np.array_equal(closed_budgets, budgets):
            raise ValueError("Closed-loop and pooled-QP budgets differ.")
        pgd = np.array([row["pgd_cost_over_osqp"] for row in rows], dtype=float)
        learned = np.array(
            [row["learned_cost_over_osqp_by_training_seed"] for row in rows],
            dtype=float,
        ).T
        episode_count = int(summary["number_of_validation_episodes"])
    elif split == "test":
        pgd = None
        learned_rows = []
        episode_count = None
        for seed in seeds:
            summary_path = run_root / f"seed_{seed}" / "test_rollout_evaluation" / "summary.json"
            with summary_path.open(encoding="utf-8") as stream:
                summary = json.load(stream)
            if summary["evaluation_split"] != "test" or not summary["test_split_used"]:
                raise ValueError(f"Expected a test evaluation: {summary_path}")
            closed = summary["closed_loop"]
            rows = closed["results_by_budget"]
            if not np.array_equal(
                [row["optimization_budget"] for row in rows], budgets
            ):
                raise ValueError("Closed-loop and pooled-QP budgets differ.")
            baseline = np.array([row["pgd_cost_over_osqp"] for row in rows], dtype=float)
            if pgd is None:
                pgd = baseline
                episode_count = int(closed["number_of_trials"])
            elif not np.array_equal(pgd, baseline) or episode_count != int(closed["number_of_trials"]):
                raise ValueError("Test seeds were not evaluated on identical episodes.")
            learned_rows.append([row["learned_cost_over_osqp"] for row in rows])
        learned = np.asarray(learned_rows, dtype=float)
    else:
        raise ValueError("split must be validation or test.")
    if learned.shape != (len(seeds), len(budgets)):
        raise ValueError("Closed-loop seed array has an unexpected shape.")
    if not np.isfinite(pgd).all() or not np.isfinite(learned).all():
        raise ValueError("Closed-loop cost ratios must be finite.")
    if np.any(pgd <= 0) or np.any(learned <= 0):
        raise ValueError("Log-scaled closed-loop cost ratios must be positive.")
    return pgd, learned, episode_count


def plot_comparison(
    budgets: np.ndarray,
    pgd_qp: np.ndarray,
    learned_qp: np.ndarray,
    pgd_closed: np.ndarray,
    learned_closed: np.ndarray,
    *,
    split: str,
    path: Path,
) -> None:
    """Plot seed means and seed ranges, without a separate band legend item."""

    qp_by_seed = learned_qp.mean(axis=2)
    qp_pgd_mean = pgd_qp.mean(axis=1)
    floor = np.finfo(float).tiny

    figure, axes = plt.subplots(1, 2, figsize=(10.3, 3.5), constrained_layout=True)
    panels = (
        (
            axes[0],
            qp_pgd_mean,
            qp_by_seed,
            "Mean normalized QP objective gap",
            f"(a) {split.capitalize()} QPs",
        ),
        (
            axes[1],
            pgd_closed,
            learned_closed,
            "Mean normalized closed-loop cost",
            f"(b) {split.capitalize()} closed-loop regulation",
        ),
    )
    for axis, pgd, learned_by_seed, ylabel, title in panels:
        axis.semilogy(
            budgets, np.maximum(pgd, floor), "o-", color="tab:blue", label="PGD"
        )
        if len(learned_by_seed) > 1:
            axis.fill_between(
                budgets,
                np.maximum(learned_by_seed.min(axis=0), floor),
                np.maximum(learned_by_seed.max(axis=0), floor),
                color="tab:green",
                alpha=0.15,
                linewidth=0,
            )
        axis.semilogy(
            budgets,
            np.maximum(learned_by_seed.mean(axis=0), floor),
            "o-",
            color="tab:green",
            linewidth=2,
            label="Ours (augmented PGD)",
        )
        axis.set_title(title)
        axis.set_xlabel("Iteration count")
        axis.set_ylabel(ylabel)
        axis.set_xlim(0, 200)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.grid(True, which="both", alpha=0.25)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    for axis in axes:
        axis.legend(fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_closed_loop_cost(
    budgets: np.ndarray,
    pgd_closed: np.ndarray,
    learned_closed: np.ndarray,
    *,
    path: Path,
) -> None:
    """Plot closed-loop cost alone, with an unlabeled OSQP reference line."""

    figure, axis = plt.subplots(figsize=(6.2, 3.5))
    axis.semilogy(budgets, pgd_closed, "o-", color="tab:blue", label="PGD")
    if len(learned_closed) > 1:
        axis.fill_between(
            budgets,
            learned_closed.min(axis=0),
            learned_closed.max(axis=0),
            color="tab:green",
            alpha=0.15,
            linewidth=0,
        )
    axis.semilogy(
        budgets,
        learned_closed.mean(axis=0),
        "o-",
        color="tab:green",
        linewidth=2,
        label="Ours (augmented PGD)",
    )
    axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
    axis.set_xlim(0, 200)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.set_xlabel("Iteration count")
    axis.set_ylabel("Mean normalized closed-loop cost")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    budgets, pgd_qp, learned_qp, qp_metadata = pool_saved_qp_gaps(
        args.run_root, seeds, split=args.split
    )
    pgd_closed, learned_closed, closed_episodes = load_closed_loop_summary(
        args.run_root, seeds, budgets, split=args.split
    )
    if qp_metadata["episodes"] != closed_episodes:
        raise ValueError("Open-loop and closed-loop episode counts differ.")

    output_dir = args.output_dir or args.run_root
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        path = output_dir / f"{args.split}_qp_and_closed_loop.{extension}"
        plot_comparison(
            budgets, pgd_qp, learned_qp, pgd_closed, learned_closed,
            split=args.split, path=path,
        )
        print(f"Saved {path}")
        closed_path = output_dir / f"{args.split}_closed_loop_cost.{extension}"
        plot_closed_loop_cost(
            budgets, pgd_closed, learned_closed, path=closed_path
        )
        print(f"Saved {closed_path}")
        if args.split == "test":
            qp_path = output_dir / f"test_pooled_qp_gap.{extension}"
            plot_gaps(budgets, pgd_qp, learned_qp, path=qp_path, xlim=(0, 200))
            print(f"Saved {qp_path}")


if __name__ == "__main__":
    main()

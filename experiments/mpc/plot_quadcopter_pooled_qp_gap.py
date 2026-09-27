"""Plot pooled validation-QP objective gaps from saved rollout evaluations.

No optimizer rollouts, controller simulations, or training are performed here.
The same held-out OSQP-rollout QPs are averaged at each iteration budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mpc.evaluate_quadcopter_test_qp_gap import plot_gaps


DEFAULT_RUN_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256"
)
DEFAULT_SEEDS = (86001, 86002, 86003)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def pool_saved_qp_gaps(
    run_root: Path,
    seeds: tuple[int, ...],
    *,
    split: str = "validation",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load [budget, QP] gaps from one split, paired across all model seeds."""

    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one distinct training seed.")
    reference_budgets = None
    reference_pgd = None
    episode_count = None
    learned_by_seed = []
    sources = []
    for seed in seeds:
        evaluation_dir = run_root / f"seed_{seed}" / f"{split}_rollout_evaluation"
        summary_path = evaluation_dir / "summary.json"
        metrics_path = evaluation_dir / "raw_metrics.npz"
        with summary_path.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        if (
            summary["evaluation_split"] != split
            or summary["test_split_used"] != (split == "test")
        ):
            raise ValueError(f"Expected a {split} evaluation: {summary_path}")
        episodes = int(summary["closed_loop"]["number_of_trials"])
        with np.load(metrics_path) as saved:
            budgets = saved["budgets"].copy()
            pgd = saved["pgd_normalized_gap"].copy()
            learned = saved["learned_normalized_gap"].copy()
        if pgd.ndim != 2 or learned.shape != pgd.shape or pgd.shape[0] != len(budgets):
            raise ValueError(f"Inconsistent saved QP-gap shapes: {metrics_path}")
        if not np.isfinite(pgd).all() or not np.isfinite(learned).all():
            raise ValueError(f"Nonfinite QP gaps: {metrics_path}")
        if reference_budgets is None:
            reference_budgets = budgets
            reference_pgd = pgd
            episode_count = episodes
        elif (
            not np.array_equal(budgets, reference_budgets)
            or not np.array_equal(pgd, reference_pgd)
            or episodes != episode_count
        ):
            raise ValueError("Training seeds were not evaluated on identical QPs and budgets.")
        learned_by_seed.append(learned)
        sources.append(str(metrics_path))

    if reference_pgd.shape[1] % episode_count:
        raise ValueError("QP count is not divisible by episode count.")
    learned_gaps = np.stack(learned_by_seed)
    learned_means = learned_gaps.mean(axis=2)
    metadata = {
        "split": split,
        "episodes": episode_count,
        "qps": int(reference_pgd.shape[1]),
        "qps_per_episode": int(reference_pgd.shape[1] // episode_count),
        "qp_source": "fixed QPs from high-accuracy OSQP closed-loop rollouts",
        "normalization": "max(0, (f(U_k)-f_OSQP)/(f(U_0)-f_OSQP))",
        "seeds": list(seeds),
        "source_raw_metrics": sources,
        "rows": [
            {
                "iterations": int(budget),
                "pgd_mean_normalized_gap": float(reference_pgd[index].mean()),
                "learned_mean_normalized_gap": float(learned_means[:, index].mean()),
                "learned_mean_normalized_gap_by_seed": learned_means[:, index].tolist(),
            }
            for index, budget in enumerate(reference_budgets)
        ],
    }
    return reference_budgets, reference_pgd, learned_gaps, metadata


def main() -> None:
    args = parse_args()
    run_root = args.run_root
    output_dir = args.output_dir or run_root
    budgets, pgd_gaps, learned_gaps, metadata = pool_saved_qp_gaps(
        run_root, tuple(args.seeds)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "pooled_validation_qp_gap.png"
    plot_gaps(budgets, pgd_gaps, learned_gaps, path=plot_path, xlim=(0, 200))
    svg_path = output_dir / "pooled_validation_qp_gap.svg"
    plot_gaps(budgets, pgd_gaps, learned_gaps, path=svg_path, xlim=(0, 200))
    summary_path = output_dir / "pooled_validation_qp_gap.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"Pooled {metadata['qps']} validation QPs from {metadata['episodes']} episodes")
    print(f"Plot: {plot_path}")
    print(f"Vector plot: {svg_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

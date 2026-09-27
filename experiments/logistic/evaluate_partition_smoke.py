"""Evaluate learned logistic NAG against its exact NAG baseline."""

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
import torch

from experiments.logistic.train_partition_smoke import load_family, split_indices
from l2o.models import OptimizerFeatureScales, RecurrentAugmentation
from l2o.rollouts import rollout_logistic_augmented_nag
from l2o.training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _oracle_map(path: Path) -> dict[int, float]:
    payload = torch.load(path, weights_only=False)
    return {
        int(index): float(objective)
        for index, objective in zip(
            payload["task_indices"], payload["objectives"], strict=True
        )
    }


def _summarize(
    baseline_gap: np.ndarray,
    learned_gap: np.ndarray,
) -> dict:
    budgets = sorted(
        {0, 1, 2, 5, 10, 20, 50, 100, 200, 500}
        & set(range(baseline_gap.shape[0]))
    )
    by_budget = []
    for budget in budgets:
        baseline = baseline_gap[budget]
        learned = learned_gap[budget]
        by_budget.append(
            {
                "iterations": budget,
                "baseline_mean_normalized_gap": float(baseline.mean()),
                "learned_mean_normalized_gap": float(learned.mean()),
                "relative_mean_change_percent": float(
                    100.0 * (learned.mean() / baseline.mean() - 1.0)
                    if baseline.mean() > 0
                    else 0.0
                ),
                "fraction_tasks_learned_better": float(np.mean(learned < baseline)),
            }
        )
    baseline_mean = baseline_gap.mean(axis=1)
    learned_mean = learned_gap.mean(axis=1)
    learned_worse = np.flatnonzero(learned_mean > baseline_mean)
    thresholds = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5)

    def first_below(values: np.ndarray, threshold: float) -> int | None:
        indices = np.flatnonzero(values <= threshold)
        return int(indices[0]) if indices.size else None

    return {
        "number_of_tasks": baseline_gap.shape[1],
        "horizon": baseline_gap.shape[0] - 1,
        "budgets": by_budget,
        "first_iteration_learned_mean_worse": (
            int(learned_worse[0]) if learned_worse.size else None
        ),
        "iterations_to_mean_normalized_gap": {
            str(threshold): {
                "baseline": first_below(baseline_mean, threshold),
                "learned": first_below(learned_mean, threshold),
            }
            for threshold in thresholds
        },
        "mean_trajectory_gap": {
            "baseline": float(baseline_gap[1:].mean()),
            "learned": float(learned_gap[1:].mean()),
            "relative_change_percent": float(
                100.0 * (learned_gap[1:].mean() / baseline_gap[1:].mean() - 1.0)
            ),
        },
    }


def _plot(
    baseline_gap: np.ndarray,
    learned_gap: np.ndarray,
    augmentation: np.ndarray,
    envelope: np.ndarray,
    path: Path,
) -> None:
    iterations = np.arange(baseline_gap.shape[0])
    figure, (gap_axis, update_axis) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for values, label, color in (
        (baseline_gap, "NAG", "#1f77b4"),
        (learned_gap, "Learned NAG", "#2ca02c"),
    ):
        clipped = np.maximum(values, 1e-14)
        gap_axis.semilogy(iterations, clipped.mean(axis=1), color=color, label=label)
        gap_axis.fill_between(
            iterations,
            np.quantile(clipped, 0.1, axis=1),
            np.quantile(clipped, 0.9, axis=1),
            color=color,
            alpha=0.18,
        )
    update_iterations = np.arange(augmentation.shape[0])
    update_axis.semilogy(
        update_iterations,
        np.maximum(augmentation.mean(axis=1), 1e-14),
        color="#2ca02c",
        label="Mean learned update",
    )
    update_axis.semilogy(
        update_iterations,
        np.maximum(envelope[:, 0], 1e-14),
        color="#111111",
        linestyle="--",
        label="Componentwise envelope",
    )
    gap_axis.set_ylabel("Normalized objective gap")
    update_axis.set_ylabel(r"Update $\ell_\infty$ norm")
    for axis in (gap_axis, update_axis):
        axis.set_xlabel("Optimization iteration")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict:
    if args.horizon <= 0 or args.threads <= 0:
        raise ValueError("horizon and threads must be positive.")
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    benchmark_dir = args.benchmark_dir or Path(config["benchmark_dir"])
    data_dir = args.data_dir or Path(config["data_dir"])
    output_dir = args.output_dir or args.checkpoint.parent / f"{args.split}_evaluation"
    with (benchmark_dir / "summary.json").open() as stream:
        benchmark_summary = json.load(stream)
    family = load_family(data_dir=data_dir, benchmark_summary=benchmark_summary)
    indices = split_indices(benchmark_summary, args.split)
    batch = family.batch(list(indices))
    task_config = config["task"]
    model_config = config["model"]
    normalization_config = model_config.get(
        "feature_normalization", {"mode": "legacy_per_task_infinity"}
    )
    normalization_mode = normalization_config["mode"]
    if normalization_mode == "fixed_training_nag_quantile":
        feature_scales = OptimizerFeatureScales.from_dict(
            normalization_config["scales"]
        )
        normalize_features = False
    elif normalization_mode == "legacy_per_task_infinity":
        feature_scales = None
        normalize_features = bool(model_config.get("normalize_features", True))
    else:
        raise ValueError(f"Unsupported feature normalization: {normalization_mode}")
    model = RecurrentAugmentation(
        input_size=2 * family.features.shape[1] + 1,
        hidden_size=int(model_config["hidden_size"]),
        output_size=family.features.shape[1],
        polynomial_degree=int(model_config["polynomial_degree"]),
        gamma=float(model_config["gamma"]),
        initial_coefficients=tuple(model_config["initial_coefficients"]),
        learn_initial_state=bool(model_config["learn_initial_state"]),
    ).double()
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    with torch.inference_mode():
        baseline = rollout_logistic_augmented_nag(
            batch,
            horizon=args.horizon,
            smoothness=float(task_config["smoothness"]),
        )
        learned = rollout_logistic_augmented_nag(
            batch,
            horizon=args.horizon,
            smoothness=float(task_config["smoothness"]),
            model=model,
            normalize_features=normalize_features,
            feature_scales=feature_scales,
        )
    oracle = _oracle_map(benchmark_dir / "oracles.pt")
    optimum = np.asarray([oracle[index] for index in indices], dtype=np.float64)
    baseline_objective = baseline.objective_history.numpy()
    learned_objective = learned.objective_history.numpy()
    initial_gap = baseline_objective[0] - optimum
    baseline_gap = np.maximum(baseline_objective - optimum, 0.0) / initial_gap
    learned_gap = np.maximum(learned_objective - optimum, 0.0) / initial_gap
    summary = _summarize(baseline_gap, learned_gap)
    summary["split"] = args.split
    summary["checkpoint"] = str(args.checkpoint)
    summary["feature_normalization"] = normalization_config
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    np.savez_compressed(
        output_dir / "trajectories.npz",
        task_indices=np.asarray(indices),
        baseline_objective=baseline_objective,
        learned_objective=learned_objective,
        optimal_objective=optimum,
        baseline_normalized_gap=baseline_gap,
        learned_normalized_gap=learned_gap,
        augmentation_norm=learned.augmentation_norm_history.numpy(),
        envelope=learned.envelope_history.numpy(),
    )
    _plot(
        baseline_gap,
        learned_gap,
        learned.augmentation_norm_history.numpy(),
        learned.envelope_history.numpy(),
        output_dir / "objective_gap_comparison.png",
    )
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {output_dir}")
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

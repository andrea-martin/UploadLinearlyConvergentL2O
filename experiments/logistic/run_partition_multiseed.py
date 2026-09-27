"""Train and validate learned logistic NAG across independent training seeds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.logistic.evaluate_partition_smoke import run as run_evaluation
from experiments.logistic.train_partition_smoke import run as run_training
from l2o.metrics import read_metric_records
from l2o.training import load_checkpoint


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)
DEFAULT_OUTPUT_ROOT = Path("outputs/logistic/mnist_partition_learning_smoke")
DEFAULT_MODEL_SEEDS = (93_001, 93_011, 93_021)
DEFAULT_BUDGETS = (0, 1, 2, 5, 10, 20, 40, 50, 65, 100, 200, 500)
DEFAULT_THRESHOLDS = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3)


def parse_model_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Model seeds must be comma-separated integers."
        ) from error
    if not seeds or any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("Model seeds must be nonnegative.")
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("Model seeds must be unique.")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--model-seeds", type=parse_model_seeds, default=DEFAULT_MODEL_SEEDS
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--training-horizon", type=int, default=40)
    parser.add_argument("--evaluation-horizon", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-task-limit", type=int, default=24)
    parser.add_argument("--validation-task-limit", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--initial-envelope", type=float, default=0.02)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--reuse-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse complete runs and resume incomplete runs (default).",
    )
    return parser.parse_args()


def _regularization_slug(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _run_directory(
    output_root: Path,
    *,
    regularization: float,
    horizon: int,
    model_seed: int,
) -> Path:
    return output_root / (
        f"lambda_{_regularization_slug(regularization)}_"
        f"horizon{horizon}_seed_{model_seed}"
    )


def _validate_checkpoint(
    checkpoint_path: Path,
    *,
    benchmark_dir: Path,
    regularization: float,
    epochs: int,
    horizon: int,
    batch_size: int,
    train_task_limit: int,
    validation_task_limit: int,
    hidden_size: int,
    gamma: float,
    initial_envelope: float,
    learning_rate: float,
    model_seed: int,
    dataloader_seed: int,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    model = config["model"]
    training = config["training"]
    expected = {
        "benchmark_dir": (config["benchmark_dir"], str(benchmark_dir)),
        "l2_regularization": (
            float(task["l2_regularization"]),
            regularization,
        ),
        "horizon": (int(task["rollout_horizon"]), horizon),
        "train_task_limit": (len(task["train_indices"]), train_task_limit),
        "validation_task_limit": (
            len(task["validation_indices"]),
            validation_task_limit,
        ),
        "hidden_size": (int(model["hidden_size"]), hidden_size),
        "gamma": (float(model["gamma"]), gamma),
        "initial_envelope": (
            float(model["initial_coefficients"][0]),
            initial_envelope,
        ),
        "epochs": (int(training["epochs"]), epochs),
        "batch_size": (int(training["batch_size"]), batch_size),
        "learning_rate": (float(training["learning_rate"]), learning_rate),
        "model_seed": (int(config["seeds"]["model"]), model_seed),
        "dataloader_seed": (
            int(config["seeds"]["dataloader"]),
            dataloader_seed,
        ),
    }
    mismatches = [name for name, (actual, target) in expected.items() if actual != target]
    if mismatches:
        details = ", ".join(
            f"{name}: {expected[name][0]!r} != {expected[name][1]!r}"
            for name in mismatches
        )
        raise ValueError(
            f"Existing checkpoint {checkpoint_path} cannot be reused ({details})."
        )
    return checkpoint


def _first_below(values: np.ndarray, threshold: float) -> int | None:
    indices = np.flatnonzero(values <= threshold)
    return int(indices[0]) if indices.size else None


def aggregate_seed_trajectories(
    seed_records: list[dict[str, Any]],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not seed_records:
        raise ValueError("At least one seed record is required.")
    loaded = [np.load(record["trajectory_path"]) for record in seed_records]
    try:
        baseline = loaded[0]["baseline_normalized_gap"]
        optimum = loaded[0]["optimal_objective"]
        task_indices = loaded[0]["task_indices"]
        for values in loaded[1:]:
            np.testing.assert_array_equal(values["task_indices"], task_indices)
            np.testing.assert_allclose(
                values["optimal_objective"], optimum, rtol=0.0, atol=0.0
            )
            np.testing.assert_allclose(
                values["baseline_normalized_gap"],
                baseline,
                rtol=1e-12,
                atol=1e-14,
            )
        learned = np.stack(
            [values["learned_normalized_gap"] for values in loaded], axis=0
        )
    finally:
        for values in loaded:
            values.close()
    horizon = baseline.shape[0] - 1
    selected_budgets = tuple(budget for budget in budgets if budget <= horizon)
    baseline_mean = baseline.mean(axis=1)
    learned_task_mean = learned.mean(axis=2)
    rows = []
    for budget in selected_budgets:
        seed_values = learned_task_mean[:, budget]
        rows.append(
            {
                "iterations": budget,
                "baseline_mean_normalized_gap": float(baseline_mean[budget]),
                "learned_mean_gap_by_training_seed": seed_values.tolist(),
                "learned_mean_gap_across_training_seeds": float(seed_values.mean()),
                "learned_sample_std_across_training_seeds": (
                    float(seed_values.std(ddof=1)) if len(seed_values) > 1 else 0.0
                ),
                "learned_min_across_training_seeds": float(seed_values.min()),
                "learned_max_across_training_seeds": float(seed_values.max()),
                "relative_change_of_seed_mean_percent": float(
                    100.0 * (seed_values.mean() / baseline_mean[budget] - 1.0)
                    if baseline_mean[budget] > 0
                    else 0.0
                ),
                "fraction_training_seeds_beating_baseline_mean": float(
                    np.mean(seed_values < baseline_mean[budget])
                ),
                "fraction_seed_task_pairs_beating_baseline": float(
                    np.mean(learned[:, budget, :] < baseline[budget][None, :])
                ),
            }
        )
    crossover_by_seed = []
    for seed_position, values in enumerate(learned_task_mean):
        worse = np.flatnonzero(values > baseline_mean)
        crossover_by_seed.append(
            {
                "model_seed": int(seed_records[seed_position]["model_seed"]),
                "first_iteration_learned_mean_worse": (
                    int(worse[0]) if worse.size else None
                ),
            }
        )
    tolerance_rows = {}
    for threshold in thresholds:
        baseline_iteration = _first_below(baseline_mean, threshold)
        learned_iterations = [
            _first_below(values, threshold) for values in learned_task_mean
        ]
        finite = [value for value in learned_iterations if value is not None]
        tolerance_rows[str(threshold)] = {
            "baseline_iterations": baseline_iteration,
            "learned_iterations_by_training_seed": learned_iterations,
            "learned_mean_iterations": float(np.mean(finite)) if finite else None,
            "learned_min_iterations": min(finite) if finite else None,
            "learned_max_iterations": max(finite) if finite else None,
            "baseline_over_learned_mean_speedup": (
                float(baseline_iteration / np.mean(finite))
                if baseline_iteration is not None and finite and np.mean(finite) > 0
                else None
            ),
        }
    summary = {
        "number_of_training_seeds": len(seed_records),
        "model_seeds": [int(record["model_seed"]) for record in seed_records],
        "dataloader_seeds": [
            int(record["dataloader_seed"]) for record in seed_records
        ],
        "number_of_validation_tasks": int(baseline.shape[1]),
        "evaluation_horizon": horizon,
        "paired_validation_tasks": True,
        "test_split_used": False,
        "results_by_budget": rows,
        "crossover_by_training_seed": crossover_by_seed,
        "iterations_to_mean_normalized_gap": tolerance_rows,
        "mean_trajectory_gap": {
            "baseline": float(baseline[1:].mean()),
            "learned_by_training_seed": [
                float(values[1:].mean()) for values in learned
            ],
            "learned_mean_across_training_seeds": float(learned[:, 1:].mean()),
            "relative_change_of_seed_mean_percent": float(
                100.0 * (learned[:, 1:].mean() / baseline[1:].mean() - 1.0)
            ),
        },
        "seed_runs": seed_records,
    }
    arrays = {
        "task_indices": task_indices,
        "baseline_normalized_gap": baseline,
        "learned_normalized_gap_by_seed": learned,
    }
    return summary, arrays


def _plot_trajectory_aggregate(
    arrays: dict[str, np.ndarray],
    *,
    model_seeds: tuple[int, ...],
    path: Path,
    split_label: str = "Validation",
) -> None:
    baseline = arrays["baseline_normalized_gap"].mean(axis=1)
    learned = arrays["learned_normalized_gap_by_seed"].mean(axis=2)
    iterations = np.arange(len(baseline))
    floor = 1e-14
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    axis.semilogy(
        iterations,
        np.maximum(baseline, floor),
        color="#1f77b4",
        linewidth=2.1,
        label="NAG",
    )
    for position, (seed, values) in enumerate(zip(model_seeds, learned, strict=True)):
        axis.semilogy(
            iterations,
            np.maximum(values, floor),
            color="#2ca02c",
            alpha=0.28,
            linewidth=1.2,
            label=f"Learned seed {seed}" if position == 0 else None,
        )
    axis.semilogy(
        iterations,
        np.maximum(learned.mean(axis=0), floor),
        color="#2ca02c",
        linewidth=2.2,
        label="Learned mean across seeds",
    )
    axis.fill_between(
        iterations,
        np.maximum(learned.min(axis=0), floor),
        np.maximum(learned.max(axis=0), floor),
        color="#2ca02c",
        alpha=0.13,
        label="Learned seed range",
    )
    axis.set_xlabel("Optimization iteration")
    axis.set_ylabel("Mean normalized objective gap")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    axis.set_title(f"{split_label} performance across training seeds")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_training_histories(seed_records: list[dict[str, Any]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 4.4))
    for record in seed_records:
        validation = [
            item
            for item in read_metric_records(Path(record["metrics_path"]))
            if item.split == "validation"
        ]
        axis.plot(
            [item.epoch + 1 for item in validation],
            [item.metrics["meta_loss"] for item in validation],
            marker="o",
            label=f"seed {record['model_seed']}",
        )
    axis.set_xlabel("Training epoch")
    axis.set_ylabel("Validation meta-loss")
    axis.grid(True, alpha=0.25)
    axis.legend()
    axis.set_title("Model-selection histories")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if min(
        args.epochs,
        args.training_horizon,
        args.evaluation_horizon,
        args.batch_size,
        args.train_task_limit,
        args.validation_task_limit,
        args.hidden_size,
        args.threads,
    ) <= 0:
        raise ValueError("Counts, sizes, and horizons must be positive.")
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    regularization = float(benchmark["task_family"]["l2_regularization"])
    run_tag = (
        f"lambda_{_regularization_slug(regularization)}_"
        f"horizon{args.training_horizon}"
    )
    aggregate_dir = args.output_root / f"{run_tag}_multiseed"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    seed_records = []
    for model_seed in args.model_seeds:
        dataloader_seed = model_seed + 1
        run_dir = _run_directory(
            args.output_root,
            regularization=regularization,
            horizon=args.training_horizon,
            model_seed=model_seed,
        )
        best_path = run_dir / "best.pt"
        latest_path = run_dir / "latest.pt"
        status = "trained"
        reusable = False
        if args.reuse_existing and latest_path.exists():
            latest = _validate_checkpoint(
                latest_path,
                benchmark_dir=args.benchmark_dir,
                regularization=regularization,
                epochs=args.epochs,
                horizon=args.training_horizon,
                batch_size=args.batch_size,
                train_task_limit=args.train_task_limit,
                validation_task_limit=args.validation_task_limit,
                hidden_size=args.hidden_size,
                gamma=args.gamma,
                initial_envelope=args.initial_envelope,
                learning_rate=args.learning_rate,
                model_seed=model_seed,
                dataloader_seed=dataloader_seed,
            )
            reusable = int(latest["epoch"]) + 1 >= args.epochs
            status = "reused_complete" if reusable else "resumed"
        if reusable:
            _validate_checkpoint(
                best_path,
                benchmark_dir=args.benchmark_dir,
                regularization=regularization,
                epochs=args.epochs,
                horizon=args.training_horizon,
                batch_size=args.batch_size,
                train_task_limit=args.train_task_limit,
                validation_task_limit=args.validation_task_limit,
                hidden_size=args.hidden_size,
                gamma=args.gamma,
                initial_envelope=args.initial_envelope,
                learning_rate=args.learning_rate,
                model_seed=model_seed,
                dataloader_seed=dataloader_seed,
            )
            print(f"Reusing completed seed {model_seed}: {best_path}", flush=True)
        else:
            resume = latest_path if status == "resumed" else None
            best_path = run_training(
                argparse.Namespace(
                    benchmark_dir=args.benchmark_dir,
                    data_dir=args.data_dir,
                    output_dir=run_dir,
                    epochs=args.epochs,
                    horizon=args.training_horizon,
                    batch_size=args.batch_size,
                    train_task_limit=args.train_task_limit,
                    validation_task_limit=args.validation_task_limit,
                    hidden_size=args.hidden_size,
                    gamma=args.gamma,
                    initial_envelope=args.initial_envelope,
                    learning_rate=args.learning_rate,
                    model_seed=model_seed,
                    dataloader_seed=dataloader_seed,
                    threads=args.threads,
                    resume=resume,
                    initialize_from=None,
                    loss_mode="relative-objective",
                    training_oracles=None,
                    terminal_gap_weight=0.0,
                    loss_start_iteration=1,
                )
            )
        evaluation_dir = run_dir / "validation_evaluation"
        summary_path = evaluation_dir / "summary.json"
        trajectory_path = evaluation_dir / "trajectories.npz"
        reuse_evaluation = False
        if args.reuse_existing and summary_path.exists() and trajectory_path.exists():
            with summary_path.open() as stream:
                evaluation_summary = json.load(stream)
            reuse_evaluation = (
                int(evaluation_summary["horizon"]) == args.evaluation_horizon
                and evaluation_summary["split"] == "validation"
                and Path(evaluation_summary["checkpoint"]) == best_path
            )
        if reuse_evaluation:
            print(f"Reusing validation evaluation for seed {model_seed}.", flush=True)
        else:
            evaluation_summary = run_evaluation(
                argparse.Namespace(
                    checkpoint=best_path,
                    benchmark_dir=args.benchmark_dir,
                    data_dir=args.data_dir,
                    output_dir=evaluation_dir,
                    split="validation",
                    horizon=args.evaluation_horizon,
                    threads=args.threads,
                )
            )
        seed_records.append(
            {
                "model_seed": model_seed,
                "dataloader_seed": dataloader_seed,
                "status": status,
                "run_directory": str(run_dir),
                "best_checkpoint": str(best_path),
                "metrics_path": str(run_dir / "metrics.jsonl"),
                "evaluation_summary_path": str(summary_path),
                "trajectory_path": str(trajectory_path),
            }
        )
    summary, arrays = aggregate_seed_trajectories(seed_records)
    summary.update(
        {
            "benchmark_directory": str(args.benchmark_dir),
            "l2_regularization": regularization,
            "training_horizon": args.training_horizon,
            "epochs": args.epochs,
        }
    )
    with (aggregate_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    np.savez_compressed(aggregate_dir / "trajectories.npz", **arrays)
    _plot_trajectory_aggregate(
        arrays,
        model_seeds=args.model_seeds,
        path=aggregate_dir / "validation_trajectory_multiseed.png",
    )
    _plot_training_histories(
        seed_records, aggregate_dir / "training_histories_multiseed.png"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Multiseed artifacts: {aggregate_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

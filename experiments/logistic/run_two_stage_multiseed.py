"""Train and validate the frozen two-stage logistic learned-NAG protocol."""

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

from experiments.logistic.evaluate_partition_smoke import run as run_evaluation
from experiments.logistic.run_partition_multiseed import (
    _plot_training_histories,
    _regularization_slug,
    aggregate_seed_trajectories,
    parse_model_seeds,
)
from experiments.logistic.train_partition_smoke import run as run_training
from l2o.training import load_checkpoint


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)
DEFAULT_OUTPUT_ROOT = Path("outputs/logistic/mnist_partition_learning_smoke")
DEFAULT_MODEL_SEEDS = (93_001, 93_011, 93_021)
THRESHOLDS = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument("--training-oracles", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--model-seeds", type=parse_model_seeds, default=DEFAULT_MODEL_SEEDS
    )
    parser.add_argument("--stage1-epochs", type=int, default=20)
    parser.add_argument("--stage1-horizon", type=int, default=100)
    parser.add_argument("--stage1-learning-rate", type=float, default=3e-3)
    parser.add_argument("--stage2-epochs", type=int, default=5)
    parser.add_argument("--stage2-horizon", type=int, default=160)
    parser.add_argument("--stage2-loss-start", type=int, default=100)
    parser.add_argument("--stage2-learning-rate", type=float, default=1e-3)
    parser.add_argument("--terminal-gap-weight", type=float, default=1.0)
    parser.add_argument("--evaluation-horizon", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-task-limit", type=int, default=24)
    parser.add_argument("--validation-task-limit", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--initial-envelope", type=float, default=0.02)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--feature-scales", type=Path, default=None)
    parser.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def stage_directories(
    output_root: Path,
    *,
    regularization: float,
    model_seed: int,
    stage1_horizon: int = 100,
    stage2_horizon: int = 160,
    stage2_loss_start: int = 100,
    stage2_learning_rate: float = 1e-3,
) -> tuple[Path, Path]:
    prefix = f"lambda_{_regularization_slug(regularization)}"
    learning_rate = f"{stage2_learning_rate:.0e}".replace("e-0", "e-")
    return (
        output_root
        / f"{prefix}_horizon{stage1_horizon}_gap_terminal1_seed_{model_seed}",
        output_root
        / (
            f"{prefix}_horizon{stage2_horizon}_late{stage2_loss_start}_"
            f"ft_lr{learning_rate}_seed_{model_seed}"
        ),
    )


def _validate_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    model_seed: int,
    horizon: int,
    epochs: int,
    learning_rate: float,
    loss_start: int,
    initialization_checkpoint: Path | None,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(path, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    model = config["model"]
    training = config["training"]
    loss = config["meta_loss"]
    envelope_mode = getattr(args, "envelope_mode", "exponential")
    expected_feature_mode = (
        "fixed_training_nag_quantile"
        if getattr(args, "feature_scales", None) is not None
        else "legacy_per_task_infinity"
    )
    expected = {
        "benchmark_dir": (config["benchmark_dir"], str(args.benchmark_dir)),
        "horizon": (int(task["rollout_horizon"]), horizon),
        "train_tasks": (len(task["train_indices"]), args.train_task_limit),
        "validation_tasks": (
            len(task["validation_indices"]),
            args.validation_task_limit,
        ),
        "hidden_size": (int(model["hidden_size"]), args.hidden_size),
        "envelope_mode": (
            model.get("envelope_mode", "exponential"),
            envelope_mode,
        ),
        "initial_envelope": (
            float(model["initial_coefficients"][0]),
            args.initial_envelope,
        ),
        "epochs": (int(training["epochs"]), epochs),
        "batch_size": (int(training["batch_size"]), args.batch_size),
        "learning_rate": (float(training["learning_rate"]), learning_rate),
        "model_seed": (int(config["seeds"]["model"]), model_seed),
        "dataloader_seed": (int(config["seeds"]["dataloader"]), model_seed + 1),
        "loss_mode": (loss["mode"], "normalized-gap-terminal"),
        "terminal_gap_weight": (
            float(loss["terminal_gap_weight"]),
            args.terminal_gap_weight,
        ),
        "loss_start": (int(loss.get("start_iteration", 1)), loss_start),
        "initialization_checkpoint": (
            config.get("initialization_checkpoint"),
            str(initialization_checkpoint) if initialization_checkpoint else None,
        ),
        "feature_normalization": (
            model.get(
                "feature_normalization", {"mode": "legacy_per_task_infinity"}
            )["mode"],
            expected_feature_mode,
        ),
    }
    if envelope_mode == "exponential":
        expected["gamma"] = (float(model["gamma"]), args.gamma)
    mismatches = [name for name, values in expected.items() if values[0] != values[1]]
    if mismatches:
        details = ", ".join(
            f"{name}: {expected[name][0]!r} != {expected[name][1]!r}"
            for name in mismatches
        )
        raise ValueError(f"Incompatible checkpoint {path} ({details}).")
    return checkpoint


def _train_stage(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    model_seed: int,
    horizon: int,
    epochs: int,
    learning_rate: float,
    loss_start: int,
    initialize_from: Path | None,
) -> tuple[Path, str]:
    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"
    status = "trained"
    resume = None
    if args.reuse_existing and latest_path.exists():
        latest = _validate_checkpoint(
            latest_path,
            args=args,
            model_seed=model_seed,
            horizon=horizon,
            epochs=epochs,
            learning_rate=learning_rate,
            loss_start=loss_start,
            initialization_checkpoint=initialize_from,
        )
        if int(latest["epoch"]) + 1 >= epochs:
            _validate_checkpoint(
                best_path,
                args=args,
                model_seed=model_seed,
                horizon=horizon,
                epochs=epochs,
                learning_rate=learning_rate,
                loss_start=loss_start,
                initialization_checkpoint=initialize_from,
            )
            print(f"Reusing complete run: {best_path}", flush=True)
            return best_path, "reused_complete"
        resume = latest_path
        status = "resumed"
    best_path = run_training(
        argparse.Namespace(
            benchmark_dir=args.benchmark_dir,
            data_dir=args.data_dir,
            output_dir=run_dir,
            epochs=epochs,
            horizon=horizon,
            batch_size=args.batch_size,
            train_task_limit=args.train_task_limit,
            validation_task_limit=args.validation_task_limit,
            hidden_size=args.hidden_size,
            gamma=args.gamma,
            envelope_mode=getattr(args, "envelope_mode", "exponential"),
            initial_envelope=args.initial_envelope,
            learning_rate=learning_rate,
            model_seed=model_seed,
            dataloader_seed=model_seed + 1,
            threads=args.threads,
            resume=resume,
            initialize_from=initialize_from if resume is None else None,
            loss_mode="normalized-gap-terminal",
            training_oracles=args.training_oracles,
            terminal_gap_weight=args.terminal_gap_weight,
            loss_start_iteration=loss_start,
            feature_scales=getattr(args, "feature_scales", None),
        )
    )
    return best_path, status


def _evaluate_stage(
    *, args: argparse.Namespace, checkpoint: Path, run_dir: Path
) -> tuple[Path, str]:
    output_dir = run_dir / "validation_evaluation"
    summary_path = output_dir / "summary.json"
    trajectory_path = output_dir / "trajectories.npz"
    if args.reuse_existing and summary_path.exists() and trajectory_path.exists():
        with summary_path.open() as stream:
            summary = json.load(stream)
        if (
            int(summary["horizon"]) == args.evaluation_horizon
            and summary["split"] == "validation"
            and Path(summary["checkpoint"]) == checkpoint
        ):
            print(f"Reusing evaluation: {summary_path}", flush=True)
            return trajectory_path, "reused_complete"
    run_evaluation(
        argparse.Namespace(
            checkpoint=checkpoint,
            benchmark_dir=args.benchmark_dir,
            data_dir=args.data_dir,
            output_dir=output_dir,
            split="validation",
            horizon=args.evaluation_horizon,
            threads=args.threads,
        )
    )
    return trajectory_path, "evaluated"


def summarize_stage_delta(
    stage1: dict[str, Any], stage2: dict[str, Any]
) -> dict[str, Any]:
    tolerance_rows = {}
    for threshold in stage1["iterations_to_mean_normalized_gap"]:
        first = stage1["iterations_to_mean_normalized_gap"][threshold]
        second = stage2["iterations_to_mean_normalized_gap"][threshold]
        paired = [
            (None if left is None or right is None else left - right)
            for left, right in zip(
                first["learned_iterations_by_training_seed"],
                second["learned_iterations_by_training_seed"],
                strict=True,
            )
        ]
        finite = [value for value in paired if value is not None]
        tolerance_rows[threshold] = {
            "stage1_iterations": first["learned_iterations_by_training_seed"],
            "stage2_iterations": second["learned_iterations_by_training_seed"],
            "stage2_iterations_saved_by_seed": paired,
            "mean_iterations_saved": float(np.mean(finite)) if finite else None,
        }
    first_crossovers = {
        row["model_seed"]: row["first_iteration_learned_mean_worse"]
        for row in stage1["crossover_by_training_seed"]
    }
    crossover_rows = []
    for row in stage2["crossover_by_training_seed"]:
        first = first_crossovers[row["model_seed"]]
        second = row["first_iteration_learned_mean_worse"]
        crossover_rows.append(
            {
                "model_seed": row["model_seed"],
                "stage1": first,
                "stage2": second,
                "stage2_delay": (
                    None if first is None or second is None else second - first
                ),
            }
        )
    return {
        "iterations_to_mean_normalized_gap": tolerance_rows,
        "crossover": crossover_rows,
    }


def _plot_comparison(
    stage1_arrays: dict[str, np.ndarray],
    stage2_arrays: dict[str, np.ndarray],
    path: Path,
) -> None:
    baseline = stage1_arrays["baseline_normalized_gap"].mean(axis=1)
    first = stage1_arrays["learned_normalized_gap_by_seed"].mean(axis=2)
    second = stage2_arrays["learned_normalized_gap_by_seed"].mean(axis=2)
    iterations = np.arange(len(baseline))
    floor = 1e-14
    figure, axis = plt.subplots(figsize=(7.7, 4.8))
    axis.semilogy(iterations, np.maximum(baseline, floor), label="NAG", linewidth=2)
    for values, label, color in (
        (first, "Stage 1", "#ff7f0e"),
        (second, "Stage 2 late-window", "#2ca02c"),
    ):
        mean = values.mean(axis=0)
        axis.semilogy(iterations, np.maximum(mean, floor), label=label, color=color)
        axis.fill_between(
            iterations,
            np.maximum(values.min(axis=0), floor),
            np.maximum(values.max(axis=0), floor),
            color=color,
            alpha=0.14,
        )
    axis.set_xlabel("Optimization iteration")
    axis.set_ylabel("Mean normalized objective gap")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    positive = (
        args.stage1_epochs,
        args.stage1_horizon,
        args.stage2_epochs,
        args.stage2_horizon,
        args.stage2_loss_start,
        args.evaluation_horizon,
        args.batch_size,
        args.train_task_limit,
        args.validation_task_limit,
        args.hidden_size,
        args.threads,
    )
    if min(positive) <= 0 or args.stage2_loss_start > args.stage2_horizon:
        raise ValueError("Counts must be positive and the late window must overlap.")
    args.training_oracles = args.training_oracles or (
        args.benchmark_dir / f"training_oracles_{args.train_task_limit}"
    )
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    regularization = float(benchmark["task_family"]["l2_regularization"])
    stage1_records = []
    stage2_records = []
    for model_seed in args.model_seeds:
        print(f"\n=== Two-stage seed {model_seed} ===", flush=True)
        stage1_dir, stage2_dir = stage_directories(
            args.output_root,
            regularization=regularization,
            model_seed=model_seed,
            stage1_horizon=args.stage1_horizon,
            stage2_horizon=args.stage2_horizon,
            stage2_loss_start=args.stage2_loss_start,
            stage2_learning_rate=args.stage2_learning_rate,
        )
        stage1_checkpoint, stage1_status = _train_stage(
            args=args,
            run_dir=stage1_dir,
            model_seed=model_seed,
            horizon=args.stage1_horizon,
            epochs=args.stage1_epochs,
            learning_rate=args.stage1_learning_rate,
            loss_start=1,
            initialize_from=None,
        )
        stage1_trajectory, stage1_eval_status = _evaluate_stage(
            args=args, checkpoint=stage1_checkpoint, run_dir=stage1_dir
        )
        stage2_checkpoint, stage2_status = _train_stage(
            args=args,
            run_dir=stage2_dir,
            model_seed=model_seed,
            horizon=args.stage2_horizon,
            epochs=args.stage2_epochs,
            learning_rate=args.stage2_learning_rate,
            loss_start=args.stage2_loss_start,
            initialize_from=stage1_checkpoint,
        )
        stage2_trajectory, stage2_eval_status = _evaluate_stage(
            args=args, checkpoint=stage2_checkpoint, run_dir=stage2_dir
        )
        common = {"model_seed": model_seed, "dataloader_seed": model_seed + 1}
        stage1_records.append(
            {
                **common,
                "status": stage1_status,
                "evaluation_status": stage1_eval_status,
                "run_directory": str(stage1_dir),
                "best_checkpoint": str(stage1_checkpoint),
                "metrics_path": str(stage1_dir / "metrics.jsonl"),
                "trajectory_path": str(stage1_trajectory),
            }
        )
        stage2_records.append(
            {
                **common,
                "status": stage2_status,
                "evaluation_status": stage2_eval_status,
                "run_directory": str(stage2_dir),
                "best_checkpoint": str(stage2_checkpoint),
                "metrics_path": str(stage2_dir / "metrics.jsonl"),
                "trajectory_path": str(stage2_trajectory),
            }
        )
    stage1_summary, stage1_arrays = aggregate_seed_trajectories(
        stage1_records, thresholds=THRESHOLDS
    )
    stage2_summary, stage2_arrays = aggregate_seed_trajectories(
        stage2_records, thresholds=THRESHOLDS
    )
    summary = {
        "benchmark_directory": str(args.benchmark_dir),
        "test_split_used": False,
        "model_seeds": list(args.model_seeds),
        "protocol": {
            "stage1": {
                "epochs": args.stage1_epochs,
                "horizon": args.stage1_horizon,
                "loss_start_iteration": 1,
                "learning_rate": args.stage1_learning_rate,
            },
            "stage2": {
                "epochs": args.stage2_epochs,
                "horizon": args.stage2_horizon,
                "loss_start_iteration": args.stage2_loss_start,
                "learning_rate": args.stage2_learning_rate,
                "fresh_optimizer": True,
            },
            "terminal_gap_weight": args.terminal_gap_weight,
            "evaluation_horizon": args.evaluation_horizon,
            "feature_scales": (
                str(args.feature_scales) if args.feature_scales is not None else None
            ),
        },
        "stage1": stage1_summary,
        "stage2": stage2_summary,
        "paired_stage2_minus_stage1": summarize_stage_delta(
            stage1_summary, stage2_summary
        ),
    }
    aggregate_dir = args.output_root / (
        f"lambda_{_regularization_slug(regularization)}_two_stage_multiseed"
    )
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    with (aggregate_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    np.savez_compressed(
        aggregate_dir / "trajectories.npz",
        task_indices=stage1_arrays["task_indices"],
        baseline_normalized_gap=stage1_arrays["baseline_normalized_gap"],
        stage1_learned_normalized_gap_by_seed=stage1_arrays[
            "learned_normalized_gap_by_seed"
        ],
        stage2_learned_normalized_gap_by_seed=stage2_arrays[
            "learned_normalized_gap_by_seed"
        ],
    )
    _plot_comparison(
        stage1_arrays,
        stage2_arrays,
        aggregate_dir / "validation_two_stage_multiseed.png",
    )
    _plot_training_histories(
        stage1_records, aggregate_dir / "stage1_training_histories.png"
    )
    _plot_training_histories(
        stage2_records, aggregate_dir / "stage2_training_histories.png"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Two-stage multiseed artifacts: {aggregate_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

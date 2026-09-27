"""Confirm the frozen two-stage logistic protocol without retuning it.

The command deliberately separates development artifacts from confirmation
artifacts.  By default, the two uncontaminated development seeds are reused,
while seed 93001 is trained again under a clean output root.  The held-out test
split is evaluated only when ``--evaluate-test`` is supplied and only after the
predeclared validation gate passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.logistic.evaluate_partition_smoke import run as run_evaluation
from experiments.logistic.run_partition_multiseed import (
    _plot_training_histories,
    _plot_trajectory_aggregate,
    _regularization_slug,
    aggregate_seed_trajectories,
    parse_model_seeds,
)
from experiments.logistic.run_two_stage_multiseed import (
    THRESHOLDS,
    _evaluate_stage,
    _plot_comparison,
    _train_stage,
    _validate_checkpoint,
    stage_directories,
    summarize_stage_delta,
)


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)
DEFAULT_DEVELOPMENT_ROOT = Path(
    "outputs/logistic/mnist_partition_learning_smoke"
)
DEFAULT_CONFIRMATION_ROOT = Path(
    "outputs/logistic/mnist_partition_learning_confirmation"
)
DEFAULT_MODEL_SEEDS = (93_001, 93_011, 93_021)
DEFAULT_CLEAN_RERUN_SEEDS = (93_001,)

# These values are the frozen protocol.  Changing them creates a new protocol,
# so they are intentionally not exposed as command-line tuning arguments.
FROZEN_PROTOCOL = {
    "stage1_epochs": 20,
    "stage1_horizon": 100,
    "stage1_learning_rate": 3e-3,
    "stage2_epochs": 5,
    "stage2_horizon": 160,
    "stage2_loss_start": 100,
    "stage2_learning_rate": 1e-3,
    "terminal_gap_weight": 1.0,
    "evaluation_horizon": 500,
    "batch_size": 2,
    "train_task_limit": 24,
    "validation_task_limit": 8,
    "hidden_size": 32,
    "gamma": 0.9,
    "initial_envelope": 0.02,
}

# Declared before opening the test split.  All independent training seeds must
# improve on NAG at both target accuracies, and any crossover must occur after
# the target reporting window.
VALIDATION_GATE = {
    "strictly_better_thresholds": (1e-2, 1e-3),
    "minimum_crossover_iteration": 300,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument("--training-oracles", type=Path, default=None)
    parser.add_argument(
        "--development-root", type=Path, default=DEFAULT_DEVELOPMENT_ROOT
    )
    parser.add_argument(
        "--confirmation-root", type=Path, default=DEFAULT_CONFIRMATION_ROOT
    )
    parser.add_argument(
        "--model-seeds", type=parse_model_seeds, default=DEFAULT_MODEL_SEEDS
    )
    parser.add_argument(
        "--clean-rerun-seeds",
        type=parse_model_seeds,
        default=DEFAULT_CLEAN_RERUN_SEEDS,
        help="Seeds trained under the clean confirmation root (default: 93001).",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Open the held-out test split, but only if validation passes.",
    )
    return parser.parse_args()


def _training_namespace(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        benchmark_dir=args.benchmark_dir,
        data_dir=args.data_dir,
        training_oracles=args.training_oracles
        or args.benchmark_dir
        / f"training_oracles_{FROZEN_PROTOCOL['train_task_limit']}",
        threads=args.threads,
        reuse_existing=args.reuse_existing,
        **FROZEN_PROTOCOL,
    )


def _metric_epoch_audit(path: Path, *, expected_epochs: int) -> dict[str, Any]:
    validation_epochs: list[int] = []
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") == "validation":
                validation_epochs.append(int(record["epoch"]))
    expected = list(range(expected_epochs))
    return {
        "path": str(path),
        "expected_validation_epochs": expected,
        "observed_validation_epochs": validation_epochs,
        "unique_and_complete": validation_epochs == expected,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_gate_result(stage2_summary: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    threshold_table = stage2_summary["iterations_to_mean_normalized_gap"]
    for threshold in VALIDATION_GATE["strictly_better_thresholds"]:
        row = threshold_table[str(threshold)]
        baseline = row["baseline_iterations"]
        learned = row["learned_iterations_by_training_seed"]
        passed = (
            baseline is not None
            and len(learned) == stage2_summary["number_of_training_seeds"]
            and all(value is not None and value < baseline for value in learned)
        )
        checks.append(
            {
                "criterion": f"all seeds beat NAG at normalized gap {threshold:g}",
                "baseline_iterations": baseline,
                "learned_iterations_by_training_seed": learned,
                "passed": passed,
            }
        )
    minimum = int(VALIDATION_GATE["minimum_crossover_iteration"])
    crossovers = [
        row["first_iteration_learned_mean_worse"]
        for row in stage2_summary["crossover_by_training_seed"]
    ]
    crossover_passed = all(value is None or value >= minimum for value in crossovers)
    checks.append(
        {
            "criterion": f"no seed-mean crossover before iteration {minimum}",
            "first_crossover_by_training_seed": crossovers,
            "passed": crossover_passed,
        }
    )
    return {
        "predeclared_gate": {
            "strictly_better_thresholds": list(
                VALIDATION_GATE["strictly_better_thresholds"]
            ),
            "minimum_crossover_iteration": minimum,
        },
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }


def _audit_seed(
    *,
    train_args: argparse.Namespace,
    model_seed: int,
    stage1_dir: Path,
    stage2_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    stage1_checkpoint = stage1_dir / "best.pt"
    stage2_checkpoint = stage2_dir / "best.pt"
    _validate_checkpoint(
        stage1_checkpoint,
        args=train_args,
        model_seed=model_seed,
        horizon=FROZEN_PROTOCOL["stage1_horizon"],
        epochs=FROZEN_PROTOCOL["stage1_epochs"],
        learning_rate=FROZEN_PROTOCOL["stage1_learning_rate"],
        loss_start=1,
        initialization_checkpoint=None,
    )
    _validate_checkpoint(
        stage2_checkpoint,
        args=train_args,
        model_seed=model_seed,
        horizon=FROZEN_PROTOCOL["stage2_horizon"],
        epochs=FROZEN_PROTOCOL["stage2_epochs"],
        learning_rate=FROZEN_PROTOCOL["stage2_learning_rate"],
        loss_start=FROZEN_PROTOCOL["stage2_loss_start"],
        initialization_checkpoint=stage1_checkpoint,
    )
    stage1_metrics = _metric_epoch_audit(
        stage1_dir / "metrics.jsonl",
        expected_epochs=FROZEN_PROTOCOL["stage1_epochs"],
    )
    stage2_metrics = _metric_epoch_audit(
        stage2_dir / "metrics.jsonl",
        expected_epochs=FROZEN_PROTOCOL["stage2_epochs"],
    )
    if not stage1_metrics["unique_and_complete"]:
        raise ValueError(f"Stage-1 metric audit failed for seed {model_seed}.")
    if not stage2_metrics["unique_and_complete"]:
        raise ValueError(f"Stage-2 metric audit failed for seed {model_seed}.")
    common = {"model_seed": model_seed, "dataloader_seed": model_seed + 1}
    stage1_record = {
        **common,
        "status": "audited_complete",
        "evaluation_status": "audited_complete",
        "run_directory": str(stage1_dir),
        "best_checkpoint": str(stage1_checkpoint),
        "checkpoint_sha256": _sha256(stage1_checkpoint),
        "metrics_path": str(stage1_dir / "metrics.jsonl"),
        "trajectory_path": str(stage1_dir / "validation_evaluation/trajectories.npz"),
    }
    stage2_record = {
        **common,
        "status": "audited_complete",
        "evaluation_status": "audited_complete",
        "run_directory": str(stage2_dir),
        "best_checkpoint": str(stage2_checkpoint),
        "checkpoint_sha256": _sha256(stage2_checkpoint),
        "metrics_path": str(stage2_dir / "metrics.jsonl"),
        "trajectory_path": str(stage2_dir / "validation_evaluation/trajectories.npz"),
    }
    audit = {
        "model_seed": model_seed,
        "stage1_metrics": stage1_metrics,
        "stage2_metrics": stage2_metrics,
        "stage1_checkpoint_sha256": stage1_record["checkpoint_sha256"],
        "stage2_checkpoint_sha256": stage2_record["checkpoint_sha256"],
    }
    return stage1_record, stage2_record, audit


def _evaluate_test(
    *, args: argparse.Namespace, stage2_records: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    test_records = []
    for record in stage2_records:
        run_dir = Path(record["run_directory"])
        checkpoint = Path(record["best_checkpoint"])
        output_dir = run_dir / "test_evaluation"
        run_evaluation(
            argparse.Namespace(
                checkpoint=checkpoint,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                output_dir=output_dir,
                split="test",
                horizon=FROZEN_PROTOCOL["evaluation_horizon"],
                threads=args.threads,
            )
        )
        test_records.append(
            {
                **record,
                "evaluation_status": "evaluated_once_on_test",
                "trajectory_path": str(output_dir / "trajectories.npz"),
            }
        )
    summary, arrays = aggregate_seed_trajectories(test_records, thresholds=THRESHOLDS)
    summary["test_split_used"] = True
    summary["paired_test_tasks"] = summary.pop("paired_validation_tasks")
    summary["number_of_test_tasks"] = summary.pop("number_of_validation_tasks")
    return summary, arrays


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.threads <= 0:
        raise ValueError("threads must be positive.")
    rerun_seeds = set(args.clean_rerun_seeds)
    model_seeds = tuple(args.model_seeds)
    if not rerun_seeds.issubset(model_seeds):
        raise ValueError("clean-rerun-seeds must be a subset of model-seeds.")
    train_args = _training_namespace(args)
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    regularization = float(benchmark["task_family"]["l2_regularization"])

    aggregate_dir = args.confirmation_root / (
        f"lambda_{_regularization_slug(regularization)}_two_stage_confirmation"
    )
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "frozen_before_test",
        "test_split_requested": bool(args.evaluate_test),
        "benchmark_directory": str(args.benchmark_dir),
        "development_root": str(args.development_root),
        "confirmation_root": str(args.confirmation_root),
        "model_seeds": list(model_seeds),
        "clean_rerun_seeds": sorted(rerun_seeds),
        "protocol": FROZEN_PROTOCOL,
        "validation_gate": {
            "strictly_better_thresholds": list(
                VALIDATION_GATE["strictly_better_thresholds"]
            ),
            "minimum_crossover_iteration": VALIDATION_GATE[
                "minimum_crossover_iteration"
            ],
        },
    }
    with (aggregate_dir / "protocol_manifest.json").open("w") as stream:
        json.dump(manifest, stream, indent=2)

    stage1_records: list[dict[str, Any]] = []
    stage2_records: list[dict[str, Any]] = []
    audits = []
    for model_seed in model_seeds:
        root = args.confirmation_root if model_seed in rerun_seeds else args.development_root
        stage1_dir, stage2_dir = stage_directories(
            root,
            regularization=regularization,
            model_seed=model_seed,
            stage1_horizon=FROZEN_PROTOCOL["stage1_horizon"],
            stage2_horizon=FROZEN_PROTOCOL["stage2_horizon"],
            stage2_loss_start=FROZEN_PROTOCOL["stage2_loss_start"],
            stage2_learning_rate=FROZEN_PROTOCOL["stage2_learning_rate"],
        )
        if model_seed in rerun_seeds:
            print(f"\n=== Clean confirmation seed {model_seed} ===", flush=True)
            stage1_checkpoint, _ = _train_stage(
                args=train_args,
                run_dir=stage1_dir,
                model_seed=model_seed,
                horizon=FROZEN_PROTOCOL["stage1_horizon"],
                epochs=FROZEN_PROTOCOL["stage1_epochs"],
                learning_rate=FROZEN_PROTOCOL["stage1_learning_rate"],
                loss_start=1,
                initialize_from=None,
            )
            _evaluate_stage(
                args=train_args, checkpoint=stage1_checkpoint, run_dir=stage1_dir
            )
            stage2_checkpoint, _ = _train_stage(
                args=train_args,
                run_dir=stage2_dir,
                model_seed=model_seed,
                horizon=FROZEN_PROTOCOL["stage2_horizon"],
                epochs=FROZEN_PROTOCOL["stage2_epochs"],
                learning_rate=FROZEN_PROTOCOL["stage2_learning_rate"],
                loss_start=FROZEN_PROTOCOL["stage2_loss_start"],
                initialize_from=stage1_checkpoint,
            )
            _evaluate_stage(
                args=train_args, checkpoint=stage2_checkpoint, run_dir=stage2_dir
            )
        else:
            print(f"\n=== Auditing reusable seed {model_seed} ===", flush=True)
        first, second, audit = _audit_seed(
            train_args=train_args,
            model_seed=model_seed,
            stage1_dir=stage1_dir,
            stage2_dir=stage2_dir,
        )
        stage1_records.append(first)
        stage2_records.append(second)
        audits.append(audit)

    stage1_summary, stage1_arrays = aggregate_seed_trajectories(
        stage1_records, thresholds=THRESHOLDS
    )
    stage2_summary, stage2_arrays = aggregate_seed_trajectories(
        stage2_records, thresholds=THRESHOLDS
    )
    gate = validation_gate_result(stage2_summary)
    summary: dict[str, Any] = {
        "benchmark_directory": str(args.benchmark_dir),
        "test_split_used": False,
        "protocol_frozen_before_test": True,
        "model_seeds": list(model_seeds),
        "protocol": FROZEN_PROTOCOL,
        "artifact_audits": audits,
        "stage1": stage1_summary,
        "stage2": stage2_summary,
        "paired_stage2_minus_stage1": summarize_stage_delta(
            stage1_summary, stage2_summary
        ),
        "validation_gate": gate,
    }
    with (aggregate_dir / "validation_summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    with (aggregate_dir / "validation_gate.json").open("w") as stream:
        json.dump(gate, stream, indent=2)
    np.savez_compressed(
        aggregate_dir / "validation_trajectories.npz",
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
        aggregate_dir / "validation_two_stage_confirmation.png",
    )
    _plot_training_histories(
        stage1_records, aggregate_dir / "stage1_training_histories.png"
    )
    _plot_training_histories(
        stage2_records, aggregate_dir / "stage2_training_histories.png"
    )

    if args.evaluate_test:
        if not gate["passed"]:
            raise RuntimeError(
                "Validation gate failed; the held-out test split was not evaluated."
            )
        test_summary, test_arrays = _evaluate_test(
            args=args, stage2_records=stage2_records
        )
        summary["test_split_used"] = True
        summary["test"] = test_summary
        with (aggregate_dir / "test_summary.json").open("w") as stream:
            json.dump(test_summary, stream, indent=2)
        np.savez_compressed(
            aggregate_dir / "test_trajectories.npz",
            task_indices=test_arrays["task_indices"],
            baseline_normalized_gap=test_arrays["baseline_normalized_gap"],
            learned_normalized_gap_by_seed=test_arrays[
                "learned_normalized_gap_by_seed"
            ],
        )
        _plot_trajectory_aggregate(
            test_arrays,
            model_seeds=model_seeds,
            path=aggregate_dir / "test_multiseed.png",
            split_label="Test",
        )
        with (aggregate_dir / "confirmation_summary.json").open("w") as stream:
            json.dump(summary, stream, indent=2)

    print(json.dumps(gate, indent=2), flush=True)
    print(f"Confirmation artifacts: {aggregate_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

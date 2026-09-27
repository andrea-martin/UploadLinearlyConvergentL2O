"""Train the same logistic LSTM without decay and evaluate its exact LGL2O guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.logistic.evaluate_same_lstm_lgl2o import run as run_evaluation
from experiments.logistic.run_partition_multiseed import (
    _regularization_slug,
    parse_model_seeds,
)
from experiments.logistic.run_two_stage_multiseed import (
    _train_stage,
    stage_directories,
)


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument("--training-oracles", type=Path, default=None)
    parser.add_argument("--feature-scales", type=Path, default=None)
    parser.add_argument("--decaying-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--decaying-root",
        type=Path,
        default=None,
        help="Root containing a matching two-stage decaying run per model seed.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/logistic/lgl2o_same_lstm"),
    )
    parser.add_argument(
        "--model-seeds", type=parse_model_seeds, default=(93_001,)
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
    parser.add_argument("--initial-envelope", type=float, default=0.02)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    counts = (
        args.stage1_epochs,
        args.stage1_horizon,
        args.stage2_epochs,
        args.stage2_horizon,
        args.evaluation_horizon,
        args.batch_size,
        args.train_task_limit,
        args.validation_task_limit,
        args.hidden_size,
        args.threads,
    )
    if min(counts) <= 0 or not 1 <= args.stage2_loss_start <= args.stage2_horizon:
        raise ValueError("Counts must be positive and the late window must overlap.")
    args.envelope_mode = "constant"
    # Kept only because the shared validator accepts the exponential protocol;
    # it is not used by the constant model.
    args.gamma = 0.9
    args.training_oracles = args.training_oracles or (
        args.benchmark_dir / f"training_oracles_{args.train_task_limit}"
    )
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    regularization = float(benchmark["task_family"]["l2_regularization"])
    if args.decaying_checkpoint is not None and args.decaying_root is not None:
        raise ValueError("Specify either decaying-checkpoint or decaying-root, not both.")
    if args.decaying_checkpoint is not None and len(args.model_seeds) != 1:
        raise ValueError("One decaying checkpoint can only pair with one model seed.")
    records = []
    for model_seed in args.model_seeds:
        print(f"\n=== Same-LSTM LGL2O seed {model_seed} ===", flush=True)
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
        if args.decaying_root is not None:
            _, decaying_stage2_dir = stage_directories(
                args.decaying_root,
                regularization=regularization,
                model_seed=model_seed,
                stage1_horizon=args.stage1_horizon,
                stage2_horizon=args.stage2_horizon,
                stage2_loss_start=args.stage2_loss_start,
                stage2_learning_rate=args.stage2_learning_rate,
            )
            decaying_checkpoint = decaying_stage2_dir / "best.pt"
            if not decaying_checkpoint.is_file():
                raise FileNotFoundError(
                    f"Missing matched decaying checkpoint: {decaying_checkpoint}"
                )
        else:
            decaying_checkpoint = args.decaying_checkpoint
        evaluation_dir = stage2_dir / "validation_lgl2o"
        summary = run_evaluation(
            argparse.Namespace(
                checkpoint=stage2_checkpoint,
                decaying_checkpoint=decaying_checkpoint,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                output_dir=evaluation_dir,
                split="validation",
                horizon=args.evaluation_horizon,
                threads=args.threads,
            )
        )
        records.append(
            {
                "model_seed": model_seed,
                "dataloader_seed": model_seed + 1,
                "stage1_status": stage1_status,
                "stage2_status": stage2_status,
                "stage1_checkpoint": str(stage1_checkpoint),
                "stage2_checkpoint": str(stage2_checkpoint),
                "evaluation_directory": str(evaluation_dir),
                "evaluation": summary,
            }
        )
    aggregate_dir = args.output_root / (
        f"lambda_{_regularization_slug(regularization)}_same_lstm_lgl2o"
    )
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "test_split_used": False,
        "comparison": "same_lstm_constant_magnitude_with_exact_lgl2o_guard",
        "model_seeds": list(args.model_seeds),
        "protocol": {
            "stage1_epochs": args.stage1_epochs,
            "stage1_horizon": args.stage1_horizon,
            "stage1_learning_rate": args.stage1_learning_rate,
            "stage2_epochs": args.stage2_epochs,
            "stage2_horizon": args.stage2_horizon,
            "stage2_loss_start": args.stage2_loss_start,
            "stage2_learning_rate": args.stage2_learning_rate,
            "terminal_gap_weight": args.terminal_gap_weight,
            "constant_initial_magnitude": args.initial_envelope,
            "evaluation_horizon": args.evaluation_horizon,
            "feature_scales": (
                str(args.feature_scales) if args.feature_scales is not None else None
            ),
            "decaying_root": (
                str(args.decaying_root) if args.decaying_root is not None else None
            ),
        },
        "seed_runs": records,
    }
    with (aggregate_dir / "summary.json").open("w") as stream:
        json.dump(result, stream, indent=2)
    print(f"Same-LSTM LGL2O artifacts: {aggregate_dir}", flush=True)
    return result


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

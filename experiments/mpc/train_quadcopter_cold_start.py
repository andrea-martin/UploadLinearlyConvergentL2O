"""Train the medium-scale cold-start learned optimizer for quadcopter MPC."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.mpc.train_quadcopter_smoke import run_training
from l2o.config import (
    AugmentationModelConfig,
    ExperimentConfig,
    QuadcopterMPCConfig,
    SeedConfig,
    TrainingConfig,
)


DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/cold_start_medium/seed_82001"
)
BASE_MODEL_SEED = 82_001
BASE_TRAIN_TASK_SEED = 71_101
VALIDATION_TASK_SEED = 72_101
TEST_TASK_SEED = 73_101
BASE_DATALOADER_SEED = 74_101
BASE_PROCESS_NOISE_SEED = 75_101


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument(
        "--seed-index",
        type=int,
        default=0,
        help="Offsets model, training-task, and dataloader seeds.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    """Construct the frozen one-seed medium cold-start experiment."""

    seed_index = int(getattr(args, "seed_index", 0))
    if seed_index < 0:
        raise ValueError("seed_index must be nonnegative.")
    return ExperimentConfig(
        name="mpc_quadcopter_cold_start_medium",
        output_dir=args.output_dir,
        task=QuadcopterMPCConfig(
            prediction_horizon=10,
            optimizer_horizon=20,
            evaluation_horizon=200,
            train_size=2_048,
            validation_size=512,
            test_size=512,
            train_spread=1.0,
            validation_spread=1.0,
            test_spread=1.0,
        ),
        model=AugmentationModelConfig(
            hidden_size=32,
            polynomial_degree=0,
            gamma=0.95,
            initial_coefficients=(0.05,),
            learn_initial_state=True,
            normalize_features=True,
        ),
        training=TrainingConfig(
            epochs=args.epochs,
            batch_size=64,
            learning_rate=2e-3,
            gradient_clip_norm=1.0,
            validation_interval=1,
            checkpoint_interval=1,
            device="cpu",
            dtype="float64",
            deterministic_algorithms=True,
            progress_interval_updates=8,
            quiet=False,
        ),
        seeds=SeedConfig(
            model=BASE_MODEL_SEED + seed_index,
            train_tasks=BASE_TRAIN_TASK_SEED + seed_index,
            validation_tasks=VALIDATION_TASK_SEED,
            test_tasks=TEST_TASK_SEED,
            dataloader=BASE_DATALOADER_SEED + seed_index,
            process_noise=BASE_PROCESS_NOISE_SEED + seed_index,
        ),
    )


def main() -> None:
    args = parse_args()
    run_training(
        build_config(args),
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()

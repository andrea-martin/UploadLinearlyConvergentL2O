"""Smoke-train learned PGD on constant-yaw QPs from complete OSQP rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from l2o.config import (
    AugmentationModelConfig,
    ExperimentConfig,
    QuadcopterRolloutMPCConfig,
    SeedConfig,
    TrainingConfig,
)
from l2o.metrics import read_metric_records
from l2o.models import OptimizerFeatureScales, RecurrentAugmentation
from l2o.reproducibility import make_generator, seed_everything
from l2o.rollouts import RecordingMode, mpc_rollout_metrics, rollout_augmented_pgd
from l2o.tasks import (
    FixedOracleMPCRolloutDataset,
    build_quadcopter_mpc_benchmark,
    estimate_rollout_feature_scales,
    load_rollout_dataset,
)
from l2o.training import SharedTrainer


DEFAULT_DATASET_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_pilot/seed_83001"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_learning_smoke/seed_86001"
)
BASE_MODEL_SEED = 86_001
BASE_DATALOADER_SEED = 86_101
TRAIN_DATASET_SEED = 83_101
VALIDATION_DATASET_SEED = 84_101
TEST_DATASET_SEED = 85_101
PROCESS_NOISE_DATASET_SEED = 84_201


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument(
        "--optimizer-horizon", type=int, default=20,
        help="Number of PGD/LSTM iterations differentiated during training.",
    )
    parser.add_argument(
        "--seed-index",
        type=int,
        default=0,
        help="Offsets the model and dataloader seeds.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    seed_index = int(getattr(args, "seed_index", 0))
    if seed_index < 0:
        raise ValueError("seed_index must be nonnegative.")
    return ExperimentConfig(
        name="mpc_quadcopter_constant_yaw_rollout_smoke",
        output_dir=args.output_dir,
        task=QuadcopterRolloutMPCConfig(
            dataset_dir=str(args.dataset_dir),
            prediction_horizon=10,
            control_horizon=30,
            optimizer_horizon=int(getattr(args, "optimizer_horizon", 20)),
            evaluation_horizon=100,
            feature_scale_quantile=0.95,
        ),
        model=AugmentationModelConfig(
            hidden_size=32,
            polynomial_degree=0,
            gamma=0.95,
            initial_coefficients=(0.05,),
            learn_initial_state=True,
            normalize_features=False,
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
            progress_interval_updates=10,
            quiet=False,
        ),
        seeds=SeedConfig(
            model=BASE_MODEL_SEED + seed_index,
            train_tasks=TRAIN_DATASET_SEED,
            validation_tasks=VALIDATION_DATASET_SEED,
            test_tasks=TEST_DATASET_SEED,
            dataloader=BASE_DATALOADER_SEED + seed_index,
            process_noise=PROCESS_NOISE_DATASET_SEED,
        ),
    )


def _loader(
    dataset: FixedOracleMPCRolloutDataset,
    *,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=dataset.collate,
        num_workers=0,
    )


def build_loaders_and_scales(
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, torch.Generator, OptimizerFeatureScales]:
    task = config.task
    if not isinstance(task, QuadcopterRolloutMPCConfig):
        raise TypeError("Expected QuadcopterRolloutMPCConfig.")
    problem = build_quadcopter_mpc_benchmark(
        horizon=task.prediction_horizon,
        dtype=torch.float64,
    ).problem
    dataset_dir = Path(task.dataset_dir)
    train, _ = load_rollout_dataset(
        dataset_dir / "train.pt",
        problem=problem,
    )
    validation, _ = load_rollout_dataset(
        dataset_dir / "validation.pt",
        problem=problem,
    )
    if (
        train.control_horizon != task.control_horizon
        or validation.control_horizon != task.control_horizon
    ):
        raise ValueError("Dataset and configuration control horizons differ.")
    feature_scales = estimate_rollout_feature_scales(
        train,
        quantile=task.feature_scale_quantile,
    )
    dataloader_generator = make_generator(config.seeds.dataloader)
    return (
        _loader(
            train,
            batch_size=config.training.batch_size,
            shuffle=True,
            generator=dataloader_generator,
        ),
        _loader(
            validation,
            batch_size=config.training.batch_size,
            shuffle=False,
        ),
        dataloader_generator,
        feature_scales,
    )


def build_model(config: ExperimentConfig) -> RecurrentAugmentation:
    dimension = config.task.prediction_horizon * 4
    return RecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=config.model.hidden_size,
        output_size=dimension,
        polynomial_degree=config.model.polynomial_degree,
        gamma=config.model.gamma,
        initial_coefficients=config.model.initial_coefficients,
        learn_initial_state=config.model.learn_initial_state,
    ).double()


def _print_summary(metrics_path: Path) -> None:
    records = list(read_metric_records(metrics_path))
    train = [record for record in records if record.split == "train"]
    validation = [record for record in records if record.split == "validation"]
    print("\nEpoch | train loss | validation loss | feasibility | envelope")
    print("------+------------+-----------------+-------------+---------")
    for train_record, validation_record in zip(train, validation, strict=True):
        print(
            f"{train_record.epoch + 1:5d} | "
            f"{train_record.metrics['meta_loss']:10.6f} | "
            f"{validation_record.metrics['meta_loss']:15.6f} | "
            f"{validation_record.metrics['max_constraint_violation']:.1e} | "
            f"{validation_record.metrics['max_envelope_violation']:.1e}"
        )


def run_training(
    config: ExperimentConfig,
    *,
    resume_from: Path | None = None,
) -> Path:
    if resume_from is None and (config.output_dir / "metrics.jsonl").exists():
        raise FileExistsError(
            f"{config.output_dir} already contains metrics. "
            "Choose a new --output-dir or pass --resume."
        )
    seed_everything(
        config.seeds.model,
        deterministic_algorithms=config.training.deterministic_algorithms,
    )
    (
        train_loader,
        validation_loader,
        dataloader_generator,
        feature_scales,
    ) = build_loaders_and_scales(config)
    print(
        "Fixed training scales: "
        f"iterate={feature_scales.iterate:.6g}, "
        f"objective={feature_scales.objective:.6g}, "
        f"gradient={feature_scales.gradient:.6g}"
    )
    model = build_model(config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    def rollout_fn(model, oracle_batch):
        return rollout_augmented_pgd(
            oracle_batch.mpc,
            horizon=config.task.optimizer_horizon,
            model=model,
            normalize_features=False,
            feature_scales=feature_scales,
            optimal_objective=oracle_batch.optimal_objective,
            initial_objective_gap=oracle_batch.initial_objective_gap,
            recording=RecordingMode.SUMMARY,
        )

    experiment_payload = config.to_dict()
    experiment_payload["feature_scaling"] = {
        "mode": "fixed_training_quantile",
        "source_split": "train",
        "quantile": config.task.feature_scale_quantile,
        "scales": feature_scales.to_dict(),
    }
    trainer = SharedTrainer(
        model=model,
        optimizer=optimizer,
        config=config.training,
        experiment_config=experiment_payload,
        output_dir=config.output_dir,
    )
    result = trainer.fit(
        train_loader=train_loader,
        validation_loader=validation_loader,
        rollout_fn=rollout_fn,
        metric_fn=mpc_rollout_metrics,
        generators={"dataloader": dataloader_generator},
        resume_from=resume_from,
    )
    _print_summary(result.metrics_path)
    if result.best_checkpoint_path is None:
        raise RuntimeError("Training produced no best checkpoint.")
    print(f"\nBest checkpoint: {result.best_checkpoint_path}")
    return result.best_checkpoint_path


def main() -> None:
    args = parse_args()
    run_training(
        build_config(args),
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()

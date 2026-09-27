"""Train bounded learned perturbations over PGD on quadcopter MPC tasks."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.mpc.profile_quadcopter_distribution import build_task_splits
from l2o.baselines import solve_mpc_batch_with_osqp
from l2o.config import (
    AugmentationModelConfig,
    ExperimentConfig,
    QuadcopterMPCConfig,
    SeedConfig,
    TrainingConfig,
)
from l2o.metrics import read_metric_records
from l2o.models import RecurrentAugmentation
from l2o.reproducibility import make_generator, seed_everything
from l2o.rollouts import RecordingMode, mpc_rollout_metrics, rollout_augmented_pgd
from l2o.tasks import FixedOracleMPCDataset, MPCBatch, OracleMPCBatch
from l2o.training import SharedTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mpc_quadcopter/learning_smoke/seed_81001"),
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        name="mpc_quadcopter_learning_smoke",
        output_dir=args.output_dir,
        task=QuadcopterMPCConfig(
            prediction_horizon=10,
            optimizer_horizon=20,
            evaluation_horizon=200,
            train_size=512,
            validation_size=128,
            test_size=128,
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
            batch_size=32,
            learning_rate=2e-3,
            gradient_clip_norm=1.0,
            validation_interval=1,
            checkpoint_interval=1,
            device="cpu",
            dtype="float64",
            deterministic_algorithms=True,
            progress_interval_updates=4,
            quiet=False,
        ),
        seeds=SeedConfig(
            model=81_001,
            train_tasks=71_001,
            validation_tasks=72_001,
            test_tasks=73_001,
            dataloader=74_001,
            process_noise=75_001,
        ),
    )


def annotate_with_oracle(tasks: MPCBatch) -> OracleMPCBatch:
    """Solve fixed tasks once; targets remain detached during meta-training."""

    with torch.no_grad():
        reference = solve_mpc_batch_with_osqp(tasks)
    return OracleMPCBatch(
        mpc=tasks,
        optimal_objective=reference.objective.detach(),
    )


def build_oracle_loader(
    batch: OracleMPCBatch,
    *,
    batch_size: int,
    shuffle: bool,
    dataloader_generator: torch.Generator | None = None,
) -> DataLoader:
    dataset = FixedOracleMPCDataset(batch)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=dataloader_generator,
        collate_fn=dataset.collate,
        num_workers=0,
    )


def build_loaders(
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, torch.Generator]:
    task = config.task
    sizes = {
        "train": task.train_size,
        "validation": task.validation_size,
        "test": task.test_size,
    }
    spreads = {
        "train": task.train_spread,
        "validation": task.validation_spread,
        "test": task.test_spread,
    }
    seeds = {
        "train": config.seeds.train_tasks,
        "validation": config.seeds.validation_tasks,
        "test": config.seeds.test_tasks,
    }
    splits, _ = build_task_splits(
        prediction_horizon=task.prediction_horizon,
        sizes=sizes,
        spreads=spreads,
        seeds=seeds,
    )
    train_batch = annotate_with_oracle(splits["train"])
    validation_batch = annotate_with_oracle(splits["validation"])
    dataloader_generator = make_generator(config.seeds.dataloader)
    return (
        build_oracle_loader(
            train_batch,
            batch_size=config.training.batch_size,
            shuffle=True,
            dataloader_generator=dataloader_generator,
        ),
        build_oracle_loader(
            validation_batch,
            batch_size=config.training.batch_size,
            shuffle=False,
        ),
        dataloader_generator,
    )


def build_model(config: ExperimentConfig) -> RecurrentAugmentation:
    control_dimension = config.task.prediction_horizon * 4
    dtype = torch.float64 if config.training.dtype == "float64" else torch.float32
    return RecurrentAugmentation(
        input_size=2 * control_dimension + 1,
        hidden_size=config.model.hidden_size,
        output_size=control_dimension,
        polynomial_degree=config.model.polynomial_degree,
        gamma=config.model.gamma,
        initial_coefficients=config.model.initial_coefficients,
        learn_initial_state=config.model.learn_initial_state,
    ).to(dtype=dtype)


def print_training_summary(metrics_path: Path) -> None:
    records = list(read_metric_records(metrics_path))
    train = [record for record in records if record.split == "train"]
    validation = [record for record in records if record.split == "validation"]
    print(
        "\nEpoch | train normalized loss | validation normalized loss "
        "| feasibility | envelope"
    )
    print(
        "------+-----------------------+----------------------------"
        "+-------------+---------"
    )
    for train_record, validation_record in zip(train, validation, strict=True):
        print(
            f"{train_record.epoch + 1:5d} | "
            f"{train_record.metrics['meta_loss']:21.8f} | "
            f"{validation_record.metrics['meta_loss']:26.8f} | "
            f"{validation_record.metrics['max_constraint_violation']:.1e} | "
            f"{validation_record.metrics['max_envelope_violation']:.1e}"
        )
    if validation:
        change = 100.0 * (
            validation[-1].metrics["meta_loss"]
            / validation[0].metrics["meta_loss"]
            - 1.0
        )
        print(f"\nValidation loss change: {change:+.2f}%")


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
    train_loader, validation_loader, dataloader_generator = build_loaders(config)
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
            normalize_features=config.model.normalize_features,
            optimal_objective=oracle_batch.optimal_objective,
            initial_objective_gap=oracle_batch.initial_objective_gap,
            recording=RecordingMode.SUMMARY,
        )

    trainer = SharedTrainer(
        model=model,
        optimizer=optimizer,
        config=config.training,
        experiment_config=config.to_dict(),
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
    if not config.training.quiet:
        print_training_summary(result.metrics_path)
    if result.best_checkpoint_path is None:
        raise RuntimeError("Training produced no best checkpoint.")
    if not config.training.quiet:
        print(f"\nLatest checkpoint: {result.latest_checkpoint_path}")
        print(f"Best checkpoint:   {result.best_checkpoint_path}")
    return result.best_checkpoint_path


def main() -> None:
    args = parse_args()
    config = build_config(args)
    run_training(config, resume_from=args.resume)


if __name__ == "__main__":
    main()

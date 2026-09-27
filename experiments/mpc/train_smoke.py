"""Run a small open-loop MPC meta-training smoke experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from l2o.config import (
    AugmentationModelConfig,
    ExperimentConfig,
    MPCConfig,
    SeedConfig,
    TrainingConfig,
)
from l2o.metrics import read_metric_records
from l2o.models import RecurrentAugmentation
from l2o.reproducibility import make_generator, seed_everything
from l2o.rollouts import RecordingMode, mpc_rollout_metrics, rollout_augmented_pgd
from l2o.tasks import (
    FixedMPCDataset,
    LinearMPCProblem,
    generate_mpc_batch,
)
from l2o.training import SharedTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mpc_smoke"),
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        name="mpc_smoke",
        output_dir=args.output_dir,
        task=MPCConfig(
            prediction_horizon=8,
            control_horizon=20,
            train_size=64,
            validation_size=32,
            test_size=32,
            optimizer_horizon=15,
            initial_state_std=(0.5, 0.5),
            process_noise_std=0.005,
            input_bound=0.25,
        ),
        model=AugmentationModelConfig(
            hidden_size=16,
            polynomial_degree=0,
            gamma=0.9,
            initial_coefficients=(0.05,),
            learn_initial_state=True,
            normalize_features=True,
        ),
        training=TrainingConfig(
            epochs=args.epochs,
            batch_size=16,
            learning_rate=3e-3,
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
            model=201,
            train_tasks=202,
            validation_tasks=203,
            test_tasks=204,
            dataloader=205,
            process_noise=206,
        ),
    )


def build_problem(config: ExperimentConfig) -> LinearMPCProblem:
    dtype = torch.float64 if config.training.dtype == "float64" else torch.float32
    task = config.task
    return LinearMPCProblem(
        dynamics=torch.tensor(task.dynamics, dtype=dtype),
        input_matrix=torch.tensor(task.input_matrix, dtype=dtype),
        state_cost=torch.diag(torch.tensor(task.state_cost_diagonal, dtype=dtype)),
        input_cost=torch.diag(torch.tensor(task.input_cost_diagonal, dtype=dtype)),
        terminal_cost=torch.diag(
            torch.tensor(task.terminal_cost_diagonal, dtype=dtype)
        ),
        horizon=task.prediction_horizon,
        input_lower_bound=-task.input_bound,
        input_upper_bound=task.input_bound,
    )


def build_loader(
    *,
    problem: LinearMPCProblem,
    size: int,
    initial_state_std: tuple[float, ...],
    task_seed: int,
    batch_size: int,
    shuffle: bool,
    dataloader_generator: torch.Generator | None = None,
) -> DataLoader:
    tasks = generate_mpc_batch(
        problem,
        batch_size=size,
        initial_state_std=initial_state_std,
        generator=make_generator(task_seed),
    )
    dataset = FixedMPCDataset(tasks)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=dataloader_generator,
        collate_fn=dataset.collate,
        num_workers=0,
    )


def print_summary(metrics_path: Path) -> None:
    records = list(read_metric_records(metrics_path))
    train = [record for record in records if record.split == "train"]
    validation = [record for record in records if record.split == "validation"]
    print("\nEpoch | train meta-loss | validation meta-loss | max violation")
    print("------+-----------------+----------------------+--------------")
    for train_record, validation_record in zip(train, validation, strict=True):
        print(
            f"{train_record.epoch + 1:5d} | "
            f"{train_record.metrics['meta_loss']:15.8f} | "
            f"{validation_record.metrics['meta_loss']:20.8f} | "
            f"{validation_record.metrics['max_constraint_violation']:.2e}"
        )
    if train and validation:
        train_change = 100.0 * (
            train[-1].metrics["meta_loss"] / train[0].metrics["meta_loss"] - 1.0
        )
        validation_change = 100.0 * (
            validation[-1].metrics["meta_loss"]
            / validation[0].metrics["meta_loss"]
            - 1.0
        )
        print(
            f"\nChange from first to final epoch: "
            f"train {train_change:+.2f}%, validation {validation_change:+.2f}%"
        )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    if args.resume is None and (config.output_dir / "metrics.jsonl").exists():
        raise FileExistsError(
            f"{config.output_dir} already contains metrics. "
            "Choose a new --output-dir or pass --resume."
        )
    seed_everything(
        config.seeds.model,
        deterministic_algorithms=config.training.deterministic_algorithms,
    )
    problem = build_problem(config)
    dataloader_generator = make_generator(config.seeds.dataloader)
    train_loader = build_loader(
        problem=problem,
        size=config.task.train_size,
        initial_state_std=config.task.initial_state_std,
        task_seed=config.seeds.train_tasks,
        batch_size=config.training.batch_size,
        shuffle=True,
        dataloader_generator=dataloader_generator,
    )
    validation_loader = build_loader(
        problem=problem,
        size=config.task.validation_size,
        initial_state_std=config.task.initial_state_std,
        task_seed=config.seeds.validation_tasks,
        batch_size=config.training.batch_size,
        shuffle=False,
    )

    control_dimension = problem.control_dimension
    model = RecurrentAugmentation(
        input_size=2 * control_dimension + 1,
        hidden_size=config.model.hidden_size,
        output_size=control_dimension,
        polynomial_degree=config.model.polynomial_degree,
        gamma=config.model.gamma,
        initial_coefficients=config.model.initial_coefficients,
        learn_initial_state=config.model.learn_initial_state,
    ).to(dtype=problem.dynamics.dtype)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    def rollout_fn(model, batch):
        return rollout_augmented_pgd(
            batch,
            horizon=config.task.optimizer_horizon,
            model=model,
            normalize_features=config.model.normalize_features,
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
        resume_from=args.resume,
    )
    print_summary(result.metrics_path)
    print(f"\nLatest checkpoint: {result.latest_checkpoint_path}")
    print(f"Best checkpoint:   {result.best_checkpoint_path}")


if __name__ == "__main__":
    main()

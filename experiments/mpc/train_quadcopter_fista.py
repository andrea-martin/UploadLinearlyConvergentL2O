"""Train a decaying per-iteration correction to standard FISTA on rollout QPs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from experiments.mpc.train_quadcopter_rollout_smoke import build_config, build_model
from l2o.config import ExperimentConfig
from l2o.models import OptimizerFeatureScales
from l2o.reproducibility import make_generator, seed_everything
from l2o.rollouts import mpc_rollout_metrics, rollout_augmented_fista, rollout_fista
from l2o.tasks import (
    FixedOracleMPCRolloutDataset,
    build_quadcopter_mpc_benchmark,
    estimate_rollout_feature_scales,
    load_rollout_dataset,
)
from l2o.training import SharedTrainer


DEFAULT_DATASET_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_confirm/seed_83001"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/learned_fista/seed_86001"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--training-horizon", type=int, default=100)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument(
        "--late-stage-weight", type=float, default=0.0,
        help="Training-only penalty for terminal objective worse than standard FISTA.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--train-episodes", type=int, default=None)
    parser.add_argument("--validation-episodes", type=int, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def build_fista_config(args: argparse.Namespace) -> ExperimentConfig:
    if args.training_horizon <= 0 or args.threads <= 0:
        raise ValueError("Training horizon and threads must be positive.")
    if args.late_stage_weight < 0:
        raise ValueError("late-stage-weight must be nonnegative.")
    base = build_config(args)
    return replace(
        base,
        name="mpc_quadcopter_rollout_augmented_standard_fista",
        task=replace(
            base.task,
            optimizer_horizon=args.training_horizon,
            evaluation_horizon=max(200, args.training_horizon),
        ),
        model=replace(base.model, gamma=args.gamma),
        training=replace(base.training, batch_size=args.batch_size),
    )


def _episode_subset(
    dataset: FixedOracleMPCRolloutDataset, episodes: int | None
) -> tuple[FixedOracleMPCRolloutDataset | Subset, int]:
    count = dataset.episode_count if episodes is None else episodes
    if count <= 0 or count > dataset.episode_count:
        raise ValueError("Episode subset size must lie within the dataset split.")
    if count == dataset.episode_count:
        return dataset, count
    return Subset(dataset, range(count * dataset.control_horizon)), count


def run_training(args: argparse.Namespace) -> Path:
    config = build_fista_config(args)
    if args.resume is None and (config.output_dir / "metrics.jsonl").exists():
        raise FileExistsError(f"{config.output_dir} already contains metrics.")
    torch.set_num_threads(args.threads)
    seed_everything(config.seeds.model, deterministic_algorithms=True)
    problem = build_quadcopter_mpc_benchmark(
        horizon=config.task.prediction_horizon, dtype=torch.float64
    ).problem
    dataset_dir = Path(config.task.dataset_dir)
    train, _ = load_rollout_dataset(dataset_dir / "train.pt", problem=problem)
    validation, _ = load_rollout_dataset(dataset_dir / "validation.pt", problem=problem)
    if train.control_horizon != config.task.control_horizon or validation.control_horizon != config.task.control_horizon:
        raise ValueError("Dataset and configured control horizons differ.")
    train_data, train_count = _episode_subset(train, args.train_episodes)
    validation_data, validation_count = _episode_subset(validation, args.validation_episodes)
    feature_scales: OptimizerFeatureScales = estimate_rollout_feature_scales(
        train, quantile=config.task.feature_scale_quantile
    )
    dataloader_generator = make_generator(config.seeds.dataloader)
    train_loader = DataLoader(
        train_data,
        batch_size=config.training.batch_size,
        shuffle=True,
        generator=dataloader_generator,
        collate_fn=train.collate,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=validation.collate,
        num_workers=0,
    )
    model = build_model(config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    def rollout_fn(model, oracle_batch):
        result = rollout_augmented_fista(
            oracle_batch.mpc,
            horizon=config.task.optimizer_horizon,
            model=model,
            normalize_features=False,
            feature_scales=feature_scales,
            optimal_objective=oracle_batch.optimal_objective,
            initial_objective_gap=oracle_batch.initial_objective_gap,
            recording="summary",
        )
        if args.late_stage_weight > 0:
            with torch.no_grad():
                fixed = rollout_fista(
                    oracle_batch.mpc, horizon=config.task.optimizer_horizon
                )
                fixed_objective = oracle_batch.mpc.objective(fixed.final_control)
            learned_objective = oracle_batch.mpc.objective(result.final_control)
            regression = torch.log1p(torch.relu(
                (learned_objective - fixed_objective)
                / oracle_batch.initial_objective_gap
            )).mean()
            result = replace(
                result,
                meta_loss=result.meta_loss + args.late_stage_weight * regression,
                terminal_regression_penalty=regression,
            )
        return result

    payload = config.to_dict()
    payload["optimizer_family"] = "standard_fista_with_decaying_projected_correction"
    payload["late_stage_weight"] = args.late_stage_weight
    payload["late_stage_comparison_iteration"] = config.task.optimizer_horizon
    payload["feature_scaling"] = {
        "mode": "fixed_training_quantile",
        "source_split": "train",
        "quantile": config.task.feature_scale_quantile,
        "scales": feature_scales.to_dict(),
    }
    payload["episode_subset"] = {
        "train_episodes": train_count,
        "validation_episodes": validation_count,
        "selection": "first_episodes_in_each_disjoint_split",
    }
    trainer = SharedTrainer(
        model=model,
        optimizer=optimizer,
        config=config.training,
        experiment_config=payload,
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
    if result.best_checkpoint_path is None:
        raise RuntimeError("Training produced no best checkpoint.")
    print(f"Best checkpoint: {result.best_checkpoint_path}", flush=True)
    return result.best_checkpoint_path


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()

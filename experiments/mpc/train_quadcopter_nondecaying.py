"""Train the nondecaying MPC proposal used unguarded and with LGL2O.

The proposal uses the same OSQP-rollout data, loss, training horizon, seeds,
optimizer settings and two-layer LSTM as the decaying learned PGD experiment.
Only the exponential envelope is replaced by a learned constant magnitude.
The loss guard is applied at evaluation time, not during proposal training.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from experiments.mpc.train_quadcopter_rollout_smoke import (
    BASE_MODEL_SEED,
    build_config as build_decaying_config,
    build_loaders_and_scales,
    _print_summary,
)
from l2o.config import ConstantAugmentationModelConfig, ExperimentConfig
from l2o.models import ConstantRecurrentAugmentation
from l2o.reproducibility import seed_everything
from l2o.rollouts import RecordingMode, mpc_rollout_metrics, rollout_augmented_pgd
from l2o.training import SharedTrainer, load_checkpoint


DEFAULT_DATASET_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_confirm/seed_83001"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_h50_nondecaying_multiseed_256"
)


def parse_seed_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated seed indices.") from error
    if not indices or any(index < 0 for index in indices):
        raise argparse.ArgumentTypeError("Seed indices must be nonnegative.")
    if len(indices) != len(set(indices)):
        raise argparse.ArgumentTypeError("Seed indices must be unique.")
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed-indices", type=parse_seed_indices, default=(0, 1, 2))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--optimizer-horizon", type=int, default=50)
    return parser.parse_args()


def build_config(args: argparse.Namespace, seed_index: int) -> ExperimentConfig:
    output_dir = args.output_root / f"seed_{BASE_MODEL_SEED + seed_index}"
    base = build_decaying_config(
        argparse.Namespace(
            dataset_dir=args.dataset_dir,
            output_dir=output_dir,
            epochs=args.epochs,
            optimizer_horizon=args.optimizer_horizon,
            seed_index=seed_index,
        )
    )
    return replace(
        base,
        name="mpc_quadcopter_constant_yaw_nondecaying_pgd_proposal",
        model=ConstantAugmentationModelConfig(
            hidden_size=base.model.hidden_size,
            initial_magnitude=base.model.initial_coefficients[0],
            learn_initial_state=base.model.learn_initial_state,
            normalize_features=base.model.normalize_features,
        ),
    )


def build_model(config: ExperimentConfig) -> ConstantRecurrentAugmentation:
    if not isinstance(config.model, ConstantAugmentationModelConfig):
        raise TypeError("Expected ConstantAugmentationModelConfig.")
    dimension = config.task.prediction_horizon * 4
    return ConstantRecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=config.model.hidden_size,
        output_size=dimension,
        learn_initial_state=config.model.learn_initial_state,
        initial_magnitude=config.model.initial_magnitude,
    ).double()


def run_training(config: ExperimentConfig, *, resume_from: Path | None = None) -> Path:
    if resume_from is None and (config.output_dir / "metrics.jsonl").exists():
        raise FileExistsError(
            f"{config.output_dir} already contains metrics; resume or choose a new root."
        )
    seed_everything(
        config.seeds.model,
        deterministic_algorithms=config.training.deterministic_algorithms,
    )
    train_loader, validation_loader, dataloader_generator, feature_scales = (
        build_loaders_and_scales(config)
    )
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
            normalize_features=config.model.normalize_features,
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
    print(f"Best checkpoint: {result.best_checkpoint_path}")
    return result.best_checkpoint_path


def _check_saved_config(path: Path, config: ExperimentConfig) -> dict:
    checkpoint = load_checkpoint(path, map_location="cpu")
    saved = checkpoint["experiment_config"]
    expected = config.to_dict()
    for key in ("task", "model", "training", "seeds"):
        if saved[key] != expected[key]:
            raise ValueError(f"{path} has a different {key} configuration.")
    return checkpoint


def main() -> None:
    args = parse_args()
    for seed_index in args.seed_indices:
        config = build_config(args, seed_index)
        best_path = config.output_dir / "best.pt"
        latest_path = config.output_dir / "latest.pt"
        if latest_path.exists():
            latest = _check_saved_config(latest_path, config)
            if int(latest["epoch"]) + 1 >= config.training.epochs:
                if not best_path.exists():
                    raise FileNotFoundError(f"Completed run is missing {best_path}.")
                _check_saved_config(best_path, config)
                print(f"Reusing completed checkpoint: {best_path}")
                continue
            print(f"Resuming seed {config.seeds.model} from {latest_path}")
            run_training(config, resume_from=latest_path)
        else:
            print(f"Training seed {config.seeds.model} in {config.output_dir}")
            run_training(config)


if __name__ == "__main__":
    main()

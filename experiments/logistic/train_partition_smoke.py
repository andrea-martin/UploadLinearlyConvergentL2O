"""Smoke-train a decaying recurrent perturbation over logistic NAG."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.logistic.benchmark_gradient_cost import ensure_mnist_files
from l2o.config import TrainingConfig
from l2o.metrics import read_metric_records
from l2o.models import (
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    RecurrentAugmentation,
)
from l2o.reproducibility import make_generator, seed_everything
from l2o.rollouts import (
    RecordingMode,
    logistic_nag_rollout_metrics,
    rollout_logistic_augmented_nag,
)
from l2o.tasks import (
    FixedLogisticPartitionDataset,
    MNISTBalancedPartitionFamily,
    build_mnist_balanced_partition_family,
    read_mnist_images,
    read_mnist_labels,
)
from l2o.training import SharedTrainer, load_checkpoint


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/seed_92001"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_learning_smoke/horizon40_seed_93001"
        ),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-task-limit", type=int, default=24)
    parser.add_argument("--validation-task-limit", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument(
        "--envelope-mode",
        choices=("exponential", "constant"),
        default="exponential",
    )
    parser.add_argument("--initial-envelope", type=float, default=0.02)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--model-seed", type=int, default=93_001)
    parser.add_argument("--dataloader-seed", type=int, default=93_002)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--initialize-from", type=Path, default=None)
    parser.add_argument(
        "--loss-mode",
        choices=("relative-objective", "normalized-gap-terminal"),
        default="relative-objective",
    )
    parser.add_argument("--training-oracles", type=Path, default=None)
    parser.add_argument("--terminal-gap-weight", type=float, default=0.0)
    parser.add_argument("--loss-start-iteration", type=int, default=1)
    parser.add_argument(
        "--feature-scales",
        type=Path,
        default=None,
        help=(
            "JSON artifact containing fixed training-only iterate, objective, "
            "and gradient scales. If omitted, use legacy per-trajectory scaling."
        ),
    )
    return parser.parse_args()


def load_feature_scales(path: Path) -> tuple[OptimizerFeatureScales, dict]:
    """Load and validate a reproducible fixed-feature calibration artifact."""

    with path.open() as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported feature-scale artifact schema.")
    if payload.get("normalization_mode") != "fixed_training_nag_quantile":
        raise ValueError("Feature-scale artifact has an unsupported mode.")
    return OptimizerFeatureScales.from_dict(payload["scales"]), payload


def load_family(
    *, data_dir: Path, benchmark_summary: dict
) -> MNISTBalancedPartitionFamily:
    files = ensure_mnist_files(data_dir, download=False)
    task_config = benchmark_summary["task_family"]
    return build_mnist_balanced_partition_family(
        images=read_mnist_images(files["train-images-idx3-ubyte.gz"]),
        digits=read_mnist_labels(files["train-labels-idx1-ubyte.gz"]),
        sample_count=int(task_config["sample_count_per_task"]),
        l2_regularization=float(task_config["l2_regularization"]),
    )


def split_indices(summary: dict, split: str) -> tuple[int, ...]:
    return tuple(int(item["index"]) for item in summary["splits"][split])


def build_loader(
    family: MNISTBalancedPartitionFamily,
    indices: tuple[int, ...],
    *,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    dataset = FixedLogisticPartitionDataset(family, indices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=dataset.collate,
        num_workers=0,
    )


def print_training_summary(metrics_path: Path) -> None:
    records = list(read_metric_records(metrics_path))
    print("\nEpoch |          train meta-loss |         validation meta-loss")
    print("------+--------------------------+-----------------------------")
    for epoch in sorted({record.epoch for record in records}):
        train = next(
            record for record in records if record.epoch == epoch and record.split == "train"
        )
        validation = next(
            record
            for record in records
            if record.epoch == epoch and record.split == "validation"
        )
        print(
            f"{epoch + 1:5d} | {train.metrics['meta_loss']:24.8f} | "
            f"{validation.metrics['meta_loss']:28.8f}"
        )


def run(args: argparse.Namespace) -> Path:
    envelope_mode = getattr(args, "envelope_mode", "exponential")
    feature_scales_path = getattr(args, "feature_scales", None)
    if min(
        args.epochs,
        args.horizon,
        args.batch_size,
        args.train_task_limit,
        args.validation_task_limit,
        args.hidden_size,
        args.threads,
    ) <= 0:
        raise ValueError("Counts and sizes must be positive.")
    if envelope_mode == "exponential" and not 0 < args.gamma < 1:
        raise ValueError("gamma must lie in (0,1) for the exponential envelope.")
    if args.initial_envelope <= 0:
        raise ValueError("the initial update magnitude must be positive.")
    if args.terminal_gap_weight < 0:
        raise ValueError("terminal-gap-weight must be nonnegative.")
    if not 1 <= args.loss_start_iteration <= args.horizon:
        raise ValueError("loss-start-iteration must lie between 1 and horizon.")
    if args.resume is not None and args.initialize_from is not None:
        raise ValueError("Use either --resume or --initialize-from, not both.")
    if args.loss_mode == "normalized-gap-terminal" and args.training_oracles is None:
        raise ValueError("normalized-gap-terminal requires --training-oracles.")
    if args.resume is None and (args.output_dir / "metrics.jsonl").exists():
        raise FileExistsError(
            f"{args.output_dir} already contains metrics; use --resume or a new directory."
        )
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark_summary = json.load(stream)
    train_indices = split_indices(benchmark_summary, "train")
    validation_indices = split_indices(benchmark_summary, "validation")
    if args.train_task_limit > len(train_indices):
        raise ValueError("train_task_limit exceeds the prepared split.")
    if args.validation_task_limit > len(validation_indices):
        raise ValueError("validation_task_limit exceeds the prepared split.")
    train_indices = train_indices[: args.train_task_limit]
    validation_indices = validation_indices[: args.validation_task_limit]

    feature_scales = None
    feature_scale_payload = None
    if feature_scales_path is not None:
        feature_scales, feature_scale_payload = load_feature_scales(
            feature_scales_path
        )
        calibrated_indices = tuple(
            int(index) for index in feature_scale_payload["source"]["task_indices"]
        )
        if calibrated_indices != train_indices:
            raise ValueError(
                "Feature scales were not calibrated on the configured training "
                "task prefix."
            )

    torch.set_num_threads(args.threads)
    seed_everything(args.model_seed)
    family = load_family(data_dir=args.data_dir, benchmark_summary=benchmark_summary)
    dataloader_generator = make_generator(args.dataloader_seed)
    train_loader = build_loader(
        family,
        train_indices,
        batch_size=args.batch_size,
        shuffle=True,
        generator=dataloader_generator,
    )
    validation_loader = build_loader(
        family,
        validation_indices,
        batch_size=args.batch_size,
        shuffle=False,
    )
    dimension = family.features.shape[1]
    if envelope_mode == "exponential":
        model = RecurrentAugmentation(
            input_size=2 * dimension + 1,
            hidden_size=args.hidden_size,
            output_size=dimension,
            polynomial_degree=0,
            gamma=args.gamma,
            initial_coefficients=(args.initial_envelope,),
            learn_initial_state=True,
        ).double()
    else:
        model = ConstantRecurrentAugmentation(
            input_size=2 * dimension + 1,
            hidden_size=args.hidden_size,
            output_size=dimension,
            initial_magnitude=args.initial_envelope,
            learn_initial_state=True,
        ).double()
    # Begin extremely close to baseline NAG while retaining gradients through
    # every recurrent layer from the first update.
    torch.nn.init.normal_(
        model.direction_network.output_layer.weight, mean=0.0, std=1e-3
    )
    torch.nn.init.zeros_(model.direction_network.output_layer.bias)
    if args.initialize_from is not None:
        source = load_checkpoint(args.initialize_from, map_location="cpu")
        source_model = source["experiment_config"]["model"]
        expected_feature_normalization = (
            {
                "mode": "fixed_training_nag_quantile",
                "scales": feature_scales.to_dict(),
            }
            if feature_scales is not None
            else {"mode": "legacy_per_task_infinity"}
        )
        expected_model = {
            "hidden_size": args.hidden_size,
            "envelope_mode": envelope_mode,
            "learn_initial_state": True,
            "feature_normalization": expected_feature_normalization,
        }
        for key, expected in expected_model.items():
            if key == "envelope_mode":
                actual = source_model.get(key, "exponential")
            elif key == "feature_normalization":
                source_normalization = source_model.get(
                    key, {"mode": "legacy_per_task_infinity"}
                )
                actual = {"mode": source_normalization["mode"]}
                if "scales" in source_normalization:
                    actual["scales"] = source_normalization["scales"]
            else:
                actual = source_model.get(key)
            if actual != expected:
                raise ValueError(
                    f"Initialization checkpoint has incompatible model {key}."
                )
        model.load_state_dict(source["model_state"], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    training_config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_clip_norm=1.0,
        validation_interval=1,
        checkpoint_interval=1,
        device="cpu",
        dtype="float64",
        deterministic_algorithms=True,
        progress_interval_updates=max(1, len(train_loader) // 3),
        quiet=False,
    )
    smoothness = float(benchmark_summary["spectral_constants"]["smoothness"])
    oracle_objectives_by_index = None
    if args.loss_mode == "normalized-gap-terminal":
        oracle_objectives_by_index = family.features.new_full((len(family),), float("nan"))
        oracle_paths = (
            args.training_oracles / "oracles.pt",
            args.benchmark_dir / "oracles.pt",
        )
        for oracle_path in oracle_paths:
            payload = torch.load(oracle_path, weights_only=False, map_location="cpu")
            for task_index, objective in zip(
                payload["task_indices"], payload["objectives"], strict=True
            ):
                oracle_objectives_by_index[int(task_index)] = float(objective)
        required_indices = torch.tensor(
            (*train_indices, *validation_indices), dtype=torch.long
        )
        if not torch.isfinite(oracle_objectives_by_index[required_indices]).all():
            raise ValueError("Oracle artifacts do not cover every configured task.")
    experiment_config = {
        "name": "logistic_partition_learning_smoke",
        "benchmark_dir": str(args.benchmark_dir),
        "data_dir": str(args.data_dir),
        "task": {
            **benchmark_summary["task_family"],
            "smoothness": smoothness,
            "train_indices": list(train_indices),
            "validation_indices": list(validation_indices),
            "rollout_horizon": args.horizon,
        },
        "model": {
            "class": type(model).__name__,
            "hidden_size": args.hidden_size,
            "polynomial_degree": 0,
            "envelope_mode": envelope_mode,
            "gamma": args.gamma if envelope_mode == "exponential" else None,
            "initial_coefficients": [args.initial_envelope],
            "learn_initial_state": True,
            "normalize_features": feature_scales is None,
            "feature_normalization": (
                {
                    "mode": "fixed_training_nag_quantile",
                    "scales": feature_scales.to_dict(),
                    "artifact": str(feature_scales_path),
                    "calibration": feature_scale_payload["calibration"],
                    "source": feature_scale_payload["source"],
                }
                if feature_scales is not None
                else {"mode": "legacy_per_task_infinity"}
            ),
        },
        "meta_loss": {
            "mode": args.loss_mode,
            "training_oracles": (
                str(args.training_oracles) if args.training_oracles is not None else None
            ),
            "terminal_gap_weight": args.terminal_gap_weight,
            "start_iteration": args.loss_start_iteration,
        },
        "initialization_checkpoint": (
            str(args.initialize_from) if args.initialize_from is not None else None
        ),
        "training": asdict(training_config),
        "seeds": {
            "model": args.model_seed,
            "dataloader": args.dataloader_seed,
        },
    }

    def rollout_fn(current_model, batch):
        optimal_objectives = (
            oracle_objectives_by_index[batch.task_indices]
            if oracle_objectives_by_index is not None
            else None
        )
        return rollout_logistic_augmented_nag(
            batch,
            horizon=args.horizon,
            smoothness=smoothness,
            model=current_model,
            normalize_features=feature_scales is None,
            feature_scales=feature_scales,
            recording=RecordingMode.SUMMARY,
            optimal_objectives=optimal_objectives,
            terminal_gap_weight=(
                args.terminal_gap_weight
                if args.loss_mode == "normalized-gap-terminal"
                else 0.0
            ),
            loss_start_iteration=args.loss_start_iteration,
        )

    trainer = SharedTrainer(
        model=model,
        optimizer=optimizer,
        config=training_config,
        experiment_config=experiment_config,
        output_dir=args.output_dir,
    )
    result = trainer.fit(
        train_loader=train_loader,
        validation_loader=validation_loader,
        rollout_fn=rollout_fn,
        metric_fn=logistic_nag_rollout_metrics,
        generators={"dataloader": dataloader_generator},
        resume_from=args.resume,
    )
    print_training_summary(result.metrics_path)
    print(f"\nBest checkpoint: {result.best_checkpoint_path}")
    return result.best_checkpoint_path


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

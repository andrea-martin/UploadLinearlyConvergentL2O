"""Meta-train the unguarded coordinatewise L2O used inside deterministic LGL2O."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from experiments.logistic.train_partition_smoke import (
    build_loader,
    load_family,
    print_training_summary,
    split_indices,
)
from l2o.config import TrainingConfig
from l2o.models import CoordinatewiseLSTMOptimizer
from l2o.reproducibility import make_generator, seed_everything
from l2o.rollouts import (
    RecordingMode,
    logistic_learned_optimizer_metrics,
    rollout_logistic_learned_optimizer,
)
from l2o.training import SharedTrainer


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument(
        "--training-oracles", type=Path, default=None
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/logistic/lgl2o/base_seed_94001"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-task-limit", type=int, default=24)
    parser.add_argument("--validation-task-limit", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=20)
    parser.add_argument("--preprocessing-scale", type=float, default=10.0)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--terminal-gap-weight", type=float, default=1.0)
    parser.add_argument("--model-seed", type=int, default=94_001)
    parser.add_argument("--dataloader-seed", type=int, default=94_002)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def _oracle_objectives(
    *,
    family_size: int,
    reference: torch.Tensor,
    paths: tuple[Path, ...],
) -> torch.Tensor:
    objectives = reference.new_full((family_size,), float("nan"))
    for path in paths:
        payload = torch.load(path, weights_only=False, map_location="cpu")
        for index, objective in zip(
            payload["task_indices"], payload["objectives"], strict=True
        ):
            objectives[int(index)] = float(objective)
    return objectives


def run(args: argparse.Namespace) -> Path:
    counts = (
        args.epochs,
        args.horizon,
        args.batch_size,
        args.train_task_limit,
        args.validation_task_limit,
        args.hidden_size,
        args.threads,
    )
    if min(counts) <= 0:
        raise ValueError("Counts and sizes must be positive.")
    if args.preprocessing_scale <= 0 or args.learning_rate <= 0:
        raise ValueError("Preprocessing scale and learning rate must be positive.")
    if args.terminal_gap_weight < 0:
        raise ValueError("terminal-gap-weight must be nonnegative.")
    if args.resume is None and (args.output_dir / "metrics.jsonl").exists():
        raise FileExistsError(
            f"{args.output_dir} already contains metrics; resume or use a new path."
        )
    args.training_oracles = args.training_oracles or (
        args.benchmark_dir / f"training_oracles_{args.train_task_limit}"
    )
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    train_indices = split_indices(benchmark, "train")[: args.train_task_limit]
    validation_indices = split_indices(benchmark, "validation")[
        : args.validation_task_limit
    ]
    if len(train_indices) != args.train_task_limit:
        raise ValueError("train-task-limit exceeds the prepared split.")
    if len(validation_indices) != args.validation_task_limit:
        raise ValueError("validation-task-limit exceeds the prepared split.")

    torch.set_num_threads(args.threads)
    seed_everything(args.model_seed)
    family = load_family(data_dir=args.data_dir, benchmark_summary=benchmark)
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
    model = CoordinatewiseLSTMOptimizer(
        hidden_size=args.hidden_size,
        preprocessing_scale=args.preprocessing_scale,
    ).double()
    torch.nn.init.normal_(model.output_layer.weight, mean=0.0, std=1e-3)
    torch.nn.init.zeros_(model.output_layer.bias)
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
    oracle_objectives = _oracle_objectives(
        family_size=len(family),
        reference=family.features,
        paths=(args.training_oracles / "oracles.pt", args.benchmark_dir / "oracles.pt"),
    )
    required = torch.tensor((*train_indices, *validation_indices), dtype=torch.long)
    if not torch.isfinite(oracle_objectives[required]).all():
        raise ValueError("Oracle artifacts do not cover all configured tasks.")
    experiment_config = {
        "name": "logistic_lgl2o_base_training",
        "method": "unguarded_coordinatewise_l2o",
        "benchmark_dir": str(args.benchmark_dir),
        "data_dir": str(args.data_dir),
        "task": {
            **benchmark["task_family"],
            "smoothness": float(benchmark["spectral_constants"]["smoothness"]),
            "train_indices": list(train_indices),
            "validation_indices": list(validation_indices),
            "rollout_horizon": args.horizon,
        },
        "model": {
            "class": "CoordinatewiseLSTMOptimizer",
            "hidden_size": args.hidden_size,
            "recurrent_layers": 2,
            "preprocessing": "andrychowicz_log_sign",
            "preprocessing_scale": args.preprocessing_scale,
            "linear_scalar_output": True,
            "decay_envelope": None,
        },
        "meta_loss": {
            "mode": "normalized-gap-terminal",
            "training_oracles": str(args.training_oracles),
            "terminal_gap_weight": args.terminal_gap_weight,
            "start_iteration": 1,
        },
        "training": asdict(training_config),
        "seeds": {
            "model": args.model_seed,
            "dataloader": args.dataloader_seed,
        },
    }

    def rollout_fn(current_model, batch):
        return rollout_logistic_learned_optimizer(
            batch,
            horizon=args.horizon,
            model=current_model,
            recording=RecordingMode.SUMMARY,
            optimal_objectives=oracle_objectives[batch.task_indices],
            terminal_gap_weight=args.terminal_gap_weight,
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
        metric_fn=logistic_learned_optimizer_metrics,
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

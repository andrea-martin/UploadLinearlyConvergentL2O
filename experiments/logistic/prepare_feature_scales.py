"""Calibrate fixed optimizer-input scales from training-only NAG trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.logistic.train_partition_smoke import load_family, split_indices
from l2o.models import OptimizerFeatureScales
from l2o.tasks import BatchedLogisticTask


DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-task-limit", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=160)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def estimate_fixed_feature_scales(
    batch: BatchedLogisticTask,
    *,
    horizon: int,
    smoothness: float,
    quantile: float = 0.95,
) -> tuple[OptimizerFeatureScales, dict]:
    """Return robust global scales without consulting validation or test tasks.

    The iterate and gradient scales are quantiles of their per-trajectory
    infinity norms along ordinary NAG.  The objective scale is the corresponding
    quantile of the initial objective, which equals log(2) for the zero-started
    balanced logistic tasks used here.  No scale changes during an optimization
    trajectory, so convergence magnitude information is retained.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if smoothness < batch.l2_regularization:
        raise ValueError("smoothness cannot be below strong convexity.")
    if not 0 < quantile <= 1:
        raise ValueError("quantile must lie in (0, 1].")

    step = batch.features.new_tensor(1.0 / smoothness)
    root_l = batch.features.new_tensor(smoothness).sqrt()
    root_mu = batch.features.new_tensor(batch.l2_regularization).sqrt()
    momentum = (root_l - root_mu) / (root_l + root_mu)
    current = batch.initial_parameters()
    previous = current.clone()
    initial_objective = batch.objective(current)
    iterate_norms = []
    gradient_norms = []

    with torch.inference_mode():
        for _ in range(horizon):
            extrapolated = current + momentum * (current - previous)
            _, gradient = batch.objective_and_gradient(extrapolated)
            iterate_norms.append(extrapolated.squeeze(-1).abs().amax(dim=1))
            gradient_norms.append(gradient.squeeze(-1).abs().amax(dim=1))
            previous, current = current, extrapolated - step * gradient

    flat_iterate = torch.stack(iterate_norms).reshape(-1)
    flat_gradient = torch.stack(gradient_norms).reshape(-1)
    scales = OptimizerFeatureScales(
        iterate=max(float(torch.quantile(flat_iterate, quantile)), 1e-12),
        objective=max(float(torch.quantile(initial_objective, quantile)), 1e-12),
        gradient=max(float(torch.quantile(flat_gradient, quantile)), 1e-12),
    )
    diagnostics = {
        "iterate_infinity_norm": {
            "minimum": float(flat_iterate.min()),
            "median": float(flat_iterate.median()),
            "maximum": float(flat_iterate.max()),
        },
        "initial_objective": {
            "minimum": float(initial_objective.min()),
            "median": float(initial_objective.median()),
            "maximum": float(initial_objective.max()),
        },
        "gradient_infinity_norm": {
            "minimum": float(flat_gradient.min()),
            "median": float(flat_gradient.median()),
            "maximum": float(flat_gradient.max()),
        },
    }
    return scales, diagnostics


def run(args: argparse.Namespace) -> dict:
    if min(args.train_task_limit, args.horizon, args.threads) <= 0:
        raise ValueError("task, horizon, and thread counts must be positive.")
    torch.set_num_threads(args.threads)
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    family = load_family(data_dir=args.data_dir, benchmark_summary=benchmark)
    available = split_indices(benchmark, "train")
    if args.train_task_limit > len(available):
        raise ValueError("train_task_limit exceeds the prepared training split.")
    task_indices = available[: args.train_task_limit]
    scales, diagnostics = estimate_fixed_feature_scales(
        family.batch(list(task_indices)),
        horizon=args.horizon,
        smoothness=float(benchmark["spectral_constants"]["smoothness"]),
        quantile=args.quantile,
    )
    payload = {
        "schema_version": 1,
        "normalization_mode": "fixed_training_nag_quantile",
        "scales": scales.to_dict(),
        "calibration": {
            "baseline": "strongly_convex_nag",
            "horizon": args.horizon,
            "quantile": args.quantile,
            "norm": "per_task_infinity",
            "objective_reference": "initial_objective",
            "no_clipping": True,
            "diagnostics": diagnostics,
        },
        "source": {
            "benchmark_directory": str(args.benchmark_dir),
            "split": "train",
            "task_indices": list(task_indices),
            "validation_or_test_tasks_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2), flush=True)
    print(f"Fixed feature scales: {args.output}", flush=True)
    return payload


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

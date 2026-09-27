"""Measure per-iteration parameter-gradient strength in logistic meta-training."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.logistic.train_partition_smoke import load_family
from l2o.models import RecurrentAugmentation
from l2o.rollouts import rollout_logistic_augmented_nag
from l2o.training import load_checkpoint


def _positive_iterations(value: str) -> tuple[int, ...]:
    try:
        iterations = tuple(sorted(set(int(item.strip()) for item in value.split(","))))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected comma-separated positive iterations."
        ) from error
    if not iterations or iterations[0] <= 0:
        raise argparse.ArgumentTypeError("Iterations must be positive.")
    return iterations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_learning_smoke/"
            "lambda_3e-3_horizon100_seed_93001/best.pt"
        ),
    )
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--iterations",
        type=_positive_iterations,
        default=(1, 5, 10, 20, 40, 60, 80, 100),
    )
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _flatten_gradients(
    gradients: tuple[torch.Tensor | None, ...],
    parameters: tuple[torch.nn.Parameter, ...],
) -> torch.Tensor:
    return torch.cat(
        [
            (torch.zeros_like(parameter) if gradient is None else gradient).reshape(-1)
            for gradient, parameter in zip(gradients, parameters, strict=True)
        ]
    )


def run(args: argparse.Namespace) -> dict:
    if args.tasks <= 0 or args.threads <= 0:
        raise ValueError("tasks and threads must be positive.")
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    benchmark_dir = args.benchmark_dir or Path(config["benchmark_dir"])
    data_dir = args.data_dir or Path(config["data_dir"])
    output_dir = args.output_dir or args.checkpoint.parent / "temporal_gradient_diagnostic"
    with (benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    family = load_family(data_dir=data_dir, benchmark_summary=benchmark)
    configured_indices = tuple(int(value) for value in config["task"]["train_indices"])
    if args.tasks > len(configured_indices):
        raise ValueError("tasks exceeds the checkpoint's training task subset.")
    task_indices = configured_indices[: args.tasks]
    horizon = int(config["task"]["rollout_horizon"])
    if args.iterations[-1] > horizon:
        raise ValueError("A requested iteration exceeds the training horizon.")
    model_config = config["model"]
    dimension = family.features.shape[1]
    model = RecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=int(model_config["hidden_size"]),
        output_size=dimension,
        polynomial_degree=int(model_config["polynomial_degree"]),
        gamma=float(model_config["gamma"]),
        initial_coefficients=tuple(model_config["initial_coefficients"]),
        learn_initial_state=bool(model_config["learn_initial_state"]),
    ).double()
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    batch = family.batch(list(task_indices))
    result = rollout_logistic_augmented_nag(
        batch,
        horizon=horizon,
        smoothness=float(config["task"]["smoothness"]),
        model=model,
        normalize_features=bool(model_config["normalize_features"]),
        record_gradient_history=False,
    )
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    total = _flatten_gradients(
        torch.autograd.grad(
            result.meta_loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        ),
        parameters,
    )
    total_norm = torch.linalg.vector_norm(total)
    if not torch.isfinite(total_norm) or float(total_norm) == 0:
        raise RuntimeError("The total meta-gradient is zero or nonfinite.")
    initial_objective = result.objective_history[0]
    rows = []
    for position, iteration in enumerate(args.iterations):
        loss = (result.objective_history[iteration] / initial_objective).mean()
        gradient = _flatten_gradients(
            torch.autograd.grad(
                loss,
                parameters,
                retain_graph=position < len(args.iterations) - 1,
                allow_unused=True,
            ),
            parameters,
        )
        norm = torch.linalg.vector_norm(gradient)
        cosine = torch.dot(gradient, total) / (norm * total_norm) if norm > 0 else norm
        rows.append(
            {
                "iteration": iteration,
                "mean_relative_objective": float(loss.detach()),
                "parameter_gradient_norm": float(norm),
                "gradient_norm_over_total_meta_gradient_norm": float(norm / total_norm),
                "cosine_with_total_meta_gradient": float(cosine),
            }
        )
        print(
            f"iteration {iteration:3d}: norm={float(norm):.4e}, "
            f"cosine={float(cosine):+.4f}",
            flush=True,
        )
    summary = {
        "checkpoint": str(args.checkpoint),
        "training_horizon": horizon,
        "task_indices": list(task_indices),
        "number_of_tasks": len(task_indices),
        "current_meta_loss": float(result.meta_loss.detach()),
        "total_meta_gradient_norm": float(total_norm),
        "measurements": rows,
        "interpretation": (
            "Each row differentiates that iteration's mean relative objective "
            "with respect to all learned-optimizer parameters."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    with (output_dir / "temporal_gradient_norms.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    iterations = np.asarray([row["iteration"] for row in rows])
    norms = np.asarray([row["parameter_gradient_norm"] for row in rows])
    cosines = np.asarray([row["cosine_with_total_meta_gradient"] for row in rows])
    figure, norm_axis = plt.subplots(figsize=(7.4, 4.5))
    cosine_axis = norm_axis.twinx()
    norm_axis.semilogy(iterations, norms, marker="o", color="#1f77b4")
    cosine_axis.plot(iterations, cosines, marker="s", color="#d62728")
    norm_axis.set_xlabel("Optimization iteration contributing the loss")
    norm_axis.set_ylabel("Parameter-gradient norm", color="#1f77b4")
    cosine_axis.set_ylabel("Cosine with total meta-gradient", color="#d62728")
    norm_axis.grid(True, which="both", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "temporal_meta_gradients.png", dpi=180)
    plt.close(figure)
    print(f"Artifacts: {output_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

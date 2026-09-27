"""Check when a full-batch logistic gradient dominates learned-update cost."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Callable
from urllib.request import urlopen

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from l2o.models import RecurrentAugmentation, build_optimizer_features
from l2o.rollouts import rollout_logistic_first_order
from l2o.tasks import (
    BinaryLogisticRegressionTask,
    build_mnist_even_odd_task_from_tensors,
    read_mnist_images,
    read_mnist_labels,
)


MNIST_FILES = {
    "train-images-idx3-ubyte.gz": (
        "https://ossci-datasets.s3.amazonaws.com/mnist/"
        "train-images-idx3-ubyte.gz",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    "train-labels-idx1-ubyte.gz": (
        "https://ossci-datasets.s3.amazonaws.com/mnist/"
        "train-labels-idx1-ubyte.gz",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
}
COMPONENT_LABELS = {
    "objective_and_gradient": "Objective + gradient",
    "network_only": "LSTM only",
    "augmentation_pipeline": "Features + LSTM",
    "complete_learned_iteration": "Gradient + features + LSTM",
}


def parse_positive_ints(value: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item.strip()) for item in value.split(",")}))
    if not values or values[0] <= 0:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/logistic/mnist_even_odd_gradient_cost"),
    )
    parser.add_argument(
        "--sample-sizes",
        type=parse_positive_ints,
        default=(1_000, 5_000, 10_000, 30_000, 60_000),
    )
    parser.add_argument("--l2-regularization", type=float, default=1e-2)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmup-repetitions", type=int, default=5)
    parser.add_argument("--verification-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=91_001)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download checksum-verified MNIST files when absent.",
    )
    return parser.parse_args()


def _md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to verify published files.
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_mnist_files(data_dir: Path, *, download: bool) -> dict[str, Path]:
    """Return checksum-verified files, downloading only missing artifacts."""

    data_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for filename, (url, expected_md5) in MNIST_FILES.items():
        path = data_dir / filename
        if path.exists() and _md5(path) != expected_md5:
            raise RuntimeError(f"Checksum mismatch for existing file: {path}")
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"Missing {path}; rerun with --download or provide the file."
                )
            temporary = path.with_suffix(path.suffix + ".part")
            with urlopen(url) as response, temporary.open("wb") as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
            if _md5(temporary) != expected_md5:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded checksum mismatch for {filename}.")
            temporary.replace(path)
        resolved[filename] = path
    return resolved


def _build_model(dimension: int, hidden_size: int) -> RecurrentAugmentation:
    return RecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=hidden_size,
        output_size=dimension,
        polynomial_degree=0,
        gamma=0.95,
        learn_initial_state=True,
        initial_coefficients=(0.05,),
    ).to(dtype=torch.float64)


def _time_components(
    task: BinaryLogisticRegressionTask,
    *,
    model: RecurrentAugmentation,
    repetitions: int,
    warmup_repetitions: int,
) -> list[dict[str, Any]]:
    parameters = torch.linspace(
        -0.01,
        0.01,
        task.dimension,
        dtype=task.features.dtype,
        device=task.features.device,
    )[:, None]
    objective, gradient = task.objective_and_gradient(parameters)
    batched_parameters = parameters[None]
    batched_objective = objective.reshape(1)
    batched_gradient = gradient[None]
    features = build_optimizer_features(
        batched_parameters,
        batched_objective,
        batched_gradient,
    )
    state = model.initial_state(1, reference=features)

    def objective_and_gradient() -> object:
        return task.objective_and_gradient(parameters)

    def network_only() -> object:
        return model(features, state, 0)

    def augmentation_pipeline() -> object:
        current_features = build_optimizer_features(
            batched_parameters,
            batched_objective,
            batched_gradient,
        )
        return model(current_features, state, 0)

    def complete_learned_iteration() -> object:
        current_objective, current_gradient = task.objective_and_gradient(parameters)
        current_features = build_optimizer_features(
            batched_parameters,
            current_objective.reshape(1),
            current_gradient[None],
        )
        return model(current_features, state, 0)

    operations: dict[str, Callable[[], object]] = {
        "objective_and_gradient": objective_and_gradient,
        "network_only": network_only,
        "augmentation_pipeline": augmentation_pipeline,
        "complete_learned_iteration": complete_learned_iteration,
    }
    with torch.inference_mode():
        for operation in operations.values():
            for _ in range(warmup_repetitions):
                operation()

    records: list[dict[str, Any]] = []
    names = tuple(operations)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with torch.inference_mode():
            for repetition in range(repetitions):
                rotated_names = names[repetition % len(names) :] + names[: repetition % len(names)]
                for name in rotated_names:
                    started = time.perf_counter_ns()
                    operations[name]()
                    elapsed = (time.perf_counter_ns() - started) * 1e-9
                    records.append(
                        {
                            "sample_count": task.sample_count,
                            "dimension": task.dimension,
                            "component": name,
                            "repetition": repetition,
                            "time_seconds": elapsed,
                        }
                    )
    finally:
        if gc_was_enabled:
            gc.enable()
    return records


def aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    keys = sorted(
        {(int(row["sample_count"]), str(row["component"])) for row in records}
    )
    for sample_count, component in keys:
        selected = np.asarray(
            [
                float(row["time_seconds"])
                for row in records
                if row["sample_count"] == sample_count
                and row["component"] == component
            ],
            dtype=np.float64,
        )
        rows.append(
            {
                "sample_count": sample_count,
                "component": component,
                "measurements": int(selected.size),
                "median_time_seconds": float(np.median(selected)),
                "q25_time_seconds": float(np.quantile(selected, 0.25)),
                "q75_time_seconds": float(np.quantile(selected, 0.75)),
            }
        )
    return rows


def _by_component(rows: list[dict[str, Any]], sample_count: int) -> dict[str, float]:
    return {
        str(row["component"]): float(row["median_time_seconds"])
        for row in rows
        if int(row["sample_count"]) == sample_count
    }


def _plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    sample_counts = sorted({int(row["sample_count"]) for row in rows})
    figure, (time_axis, ratio_axis) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    styles = {
        "objective_and_gradient": ("o", "#1f77b4"),
        "network_only": ("^", "#9467bd"),
        "augmentation_pipeline": ("s", "#2ca02c"),
        "complete_learned_iteration": ("D", "#d62728"),
    }
    for component, label in COMPONENT_LABELS.items():
        selected = [
            next(
                row
                for row in rows
                if row["sample_count"] == count and row["component"] == component
            )
            for count in sample_counts
        ]
        marker, color = styles[component]
        medians = np.asarray([row["median_time_seconds"] for row in selected]) * 1e3
        q25 = np.asarray([row["q25_time_seconds"] for row in selected]) * 1e3
        q75 = np.asarray([row["q75_time_seconds"] for row in selected]) * 1e3
        time_axis.plot(sample_counts, medians, marker=marker, color=color, label=label)
        time_axis.fill_between(sample_counts, q25, q75, color=color, alpha=0.14)
    ratios = []
    for count in sample_counts:
        timings = _by_component(rows, count)
        ratios.append(
            timings["objective_and_gradient"] / timings["augmentation_pipeline"]
        )
    ratio_axis.plot(sample_counts, ratios, marker="o", color="#111111")
    ratio_axis.axhline(1.0, color="#777777", linestyle="--", linewidth=1.0)
    for axis in (time_axis, ratio_axis):
        axis.set_xscale("log")
        axis.grid(True, which="both", alpha=0.25)
        axis.set_xlabel("Number of full-batch samples")
    time_axis.set_yscale("log")
    time_axis.set_ylabel("Median CPU time [ms]")
    time_axis.legend(fontsize=8)
    ratio_axis.set_yscale("log")
    ratio_axis.set_ylabel("Gradient time / augmentation time")
    ratio_axis.set_title("Above 1: gradient dominates")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if min(
        args.hidden_size,
        args.repetitions,
        args.warmup_repetitions,
        args.verification_iterations,
        args.threads,
    ) <= 0:
        raise ValueError("Sizes, repetitions, verification iterations, and threads must be positive.")
    if args.l2_regularization <= 0:
        raise ValueError("l2_regularization must be positive.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    files = ensure_mnist_files(args.data_dir, download=args.download)
    images = read_mnist_images(files["train-images-idx3-ubyte.gz"])
    digits = read_mnist_labels(files["train-labels-idx1-ubyte.gz"])
    if max(args.sample_sizes) > images.shape[0]:
        raise ValueError("A requested sample size exceeds the MNIST training set.")

    model = _build_model(images.shape[1] * images.shape[2] + 1, args.hidden_size)
    model.eval()
    raw_records: list[dict[str, Any]] = []
    largest_task: BinaryLogisticRegressionTask | None = None
    for sample_count in args.sample_sizes:
        task = build_mnist_even_odd_task_from_tensors(
            images=images,
            digits=digits,
            sample_count=sample_count,
            l2_regularization=args.l2_regularization,
        )
        largest_task = task
        raw_records.extend(
            _time_components(
                task,
                model=model,
                repetitions=args.repetitions,
                warmup_repetitions=args.warmup_repetitions,
            )
        )
    assert largest_task is not None
    aggregate = aggregate_records(raw_records)
    dominance = []
    for sample_count in args.sample_sizes:
        timings = _by_component(aggregate, sample_count)
        ratio = timings["objective_and_gradient"] / timings["augmentation_pipeline"]
        dominance.append(
            {
                "sample_count": sample_count,
                "gradient_to_augmentation_ratio": ratio,
                "augmentation_fraction_of_gradient": 1.0 / ratio,
                "gradient_dominates_augmentation": ratio > 1.0,
                "complete_iteration_over_gradient_ratio": (
                    timings["complete_learned_iteration"]
                    / timings["objective_and_gradient"]
                ),
            }
        )

    verification = {}
    with torch.inference_mode():
        for method in ("gd", "nag"):
            rollout = rollout_logistic_first_order(
                largest_task,
                iterations=args.verification_iterations,
                method=method,
            )
            verification[method] = {
                "initial_objective": float(rollout.objective_history[0]),
                "final_objective": float(rollout.objective_history[-1]),
                "initial_gradient_norm": float(rollout.gradient_norm_history[0]),
                "final_gradient_norm": float(rollout.gradient_norm_history[-1]),
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "raw_timings.csv", raw_records)
    _write_csv(args.output_dir / "aggregate_timings.csv", aggregate)
    _plot(aggregate, args.output_dir / "gradient_cost_comparison.png")
    summary = {
        "purpose": (
            "Cost-premise diagnostic only; the recurrent network is randomly "
            "initialized and no learned-optimizer performance claim is made."
        ),
        "task": {
            "dataset": "MNIST training set, deterministic even-versus-odd binary task",
            "samples_available": int(images.shape[0]),
            "dimension_including_intercept": int(largest_task.dimension),
            "l2_regularization": args.l2_regularization,
            "dtype": str(largest_task.features.dtype),
        },
        "network": {
            "architecture": "two-layer LSTMCell plus linear output and decay envelope",
            "hidden_size": args.hidden_size,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        },
        "timing_protocol": {
            "device": "cpu",
            "threads": args.threads,
            "repetitions": args.repetitions,
            "warmup_repetitions": args.warmup_repetitions,
            "statistic": "median with interquartile range",
            "python": sys.version,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "dominance": dominance,
        "baseline_sanity_check": verification,
    }
    with (args.output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    return summary


def main() -> None:
    args = parse_args()
    summary = run(args)
    print("Full-batch logistic gradient-cost diagnostic")
    for row in summary["dominance"]:
        verdict = "yes" if row["gradient_dominates_augmentation"] else "no"
        print(
            f"  N={row['sample_count']:>6d}: gradient/augmentation="
            f"{row['gradient_to_augmentation_ratio']:.2f}x; dominates={verdict}"
        )
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()

"""Benchmark batch-one NAG and learned-NAG inference wall-clock time."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.logistic.train_partition_smoke import load_family, split_indices
from l2o.models import RecurrentAugmentation, build_optimizer_features
from l2o.tasks import BatchedLogisticTask
from l2o.training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--evaluation-summary", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--timing-horizon", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup-iterations", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def _build_model(checkpoint: dict[str, Any], dimension: int) -> RecurrentAugmentation:
    config = checkpoint["experiment_config"]["model"]
    model = RecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=int(config["hidden_size"]),
        output_size=dimension,
        polynomial_degree=int(config["polynomial_degree"]),
        gamma=float(config["gamma"]),
        initial_coefficients=tuple(config["initial_coefficients"]),
        learn_initial_state=bool(config["learn_initial_state"]),
    ).double()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model


def _run_nag(batch: BatchedLogisticTask, *, horizon: int, smoothness: float) -> None:
    step = batch.features.new_tensor(1.0 / smoothness)
    root_l = batch.features.new_tensor(smoothness).sqrt()
    root_mu = batch.features.new_tensor(batch.l2_regularization).sqrt()
    momentum = (root_l - root_mu) / (root_l + root_mu)
    current = batch.initial_parameters()
    previous = current.clone()
    for _ in range(horizon):
        extrapolated = current + momentum * (current - previous)
        _, gradient = batch.objective_and_gradient(extrapolated)
        previous, current = current, extrapolated - step * gradient


def _run_learned_nag(
    batch: BatchedLogisticTask,
    *,
    horizon: int,
    smoothness: float,
    model: RecurrentAugmentation,
    normalize_features: bool,
) -> None:
    step = batch.features.new_tensor(1.0 / smoothness)
    root_l = batch.features.new_tensor(smoothness).sqrt()
    root_mu = batch.features.new_tensor(batch.l2_regularization).sqrt()
    momentum = (root_l - root_mu) / (root_l + root_mu)
    current = batch.initial_parameters()
    previous = current.clone()
    state = model.initial_state(batch.batch_size, reference=current)
    for iteration in range(horizon):
        extrapolated = current + momentum * (current - previous)
        objective, gradient = batch.objective_and_gradient(extrapolated)
        baseline_next = extrapolated - step * gradient
        features = build_optimizer_features(
            extrapolated, objective, gradient, normalize=normalize_features
        )
        flat_augmentation, state = model(features, state, iteration)
        previous, current = current, baseline_next + flat_augmentation.unsqueeze(-1)


def summarize_runtime(
    records: list[dict[str, Any]], evaluation: dict[str, Any]
) -> dict[str, Any]:
    by_solver = {}
    for solver in ("nag", "learned_nag"):
        values = np.asarray(
            [row["seconds_per_iteration"] for row in records if row["solver"] == solver]
        )
        by_solver[solver] = {
            "measurements": int(values.size),
            "median_seconds_per_iteration": float(np.median(values)),
            "q25_seconds_per_iteration": float(np.quantile(values, 0.25)),
            "q75_seconds_per_iteration": float(np.quantile(values, 0.75)),
        }
    baseline_time = by_solver["nag"]["median_seconds_per_iteration"]
    learned_time = by_solver["learned_nag"]["median_seconds_per_iteration"]
    thresholds = {}
    for threshold, iterations in evaluation[
        "iterations_to_mean_normalized_gap"
    ].items():
        baseline_iterations = iterations["baseline"]
        learned_iterations = iterations["learned"]
        baseline_seconds = (
            None if baseline_iterations is None else baseline_iterations * baseline_time
        )
        learned_seconds = (
            None if learned_iterations is None else learned_iterations * learned_time
        )
        thresholds[threshold] = {
            "baseline_iterations": baseline_iterations,
            "learned_iterations": learned_iterations,
            "estimated_baseline_seconds": baseline_seconds,
            "estimated_learned_seconds": learned_seconds,
            "estimated_wall_clock_speedup": (
                None
                if baseline_seconds is None or learned_seconds in (None, 0)
                else baseline_seconds / learned_seconds
            ),
        }
    return {
        "timing": by_solver,
        "learned_over_baseline_iteration_cost_ratio": learned_time / baseline_time,
        "thresholds": thresholds,
        "time_to_tolerance_method": (
            "Iteration counts from the paired validation evaluation multiplied by "
            "the measured median batch-one seconds per iteration."
        ),
    }


def _plot(summary: dict[str, Any], path: Path) -> None:
    rows = [
        (float(threshold), values)
        for threshold, values in summary["thresholds"].items()
        if values["estimated_wall_clock_speedup"] is not None
    ]
    rows.sort(reverse=True)
    tolerances = [threshold for threshold, _ in rows]
    speedups = [values["estimated_wall_clock_speedup"] for _, values in rows]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(tolerances, speedups, marker="o", color="#2ca02c")
    axis.axhline(1.0, color="#222222", linestyle="--", linewidth=1)
    axis.set_xlabel("Mean normalized-gap tolerance")
    axis.set_ylabel("NAG time / learned-NAG time")
    axis.set_xscale("log")
    axis.invert_xaxis()
    axis.grid(True, which="both", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if min(
        args.tasks,
        args.timing_horizon,
        args.repetitions,
        args.warmup_iterations,
        args.threads,
    ) <= 0:
        raise ValueError("Timing counts must be positive.")
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    benchmark_dir = args.benchmark_dir or Path(config["benchmark_dir"])
    data_dir = args.data_dir or Path(config["data_dir"])
    evaluation_summary = args.evaluation_summary or (
        args.checkpoint.parent / f"{args.split}_evaluation" / "summary.json"
    )
    output_dir = args.output_dir or args.checkpoint.parent / "runtime_benchmark"
    with (benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    with evaluation_summary.open() as stream:
        evaluation = json.load(stream)
    if evaluation["split"] != args.split:
        raise ValueError("The evaluation summary uses a different split.")
    family = load_family(data_dir=data_dir, benchmark_summary=benchmark)
    indices = split_indices(benchmark, args.split)
    if args.tasks > len(indices):
        raise ValueError("tasks exceeds the selected split.")
    indices = indices[: args.tasks]
    model = _build_model(checkpoint, family.features.shape[1])
    smoothness = float(config["task"]["smoothness"])
    normalize_features = bool(config["model"]["normalize_features"])
    records = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with torch.inference_mode():
            for task_index in indices:
                batch = family.batch([task_index])
                _run_nag(
                    batch, horizon=args.warmup_iterations, smoothness=smoothness
                )
                _run_learned_nag(
                    batch,
                    horizon=args.warmup_iterations,
                    smoothness=smoothness,
                    model=model,
                    normalize_features=normalize_features,
                )
                for repetition in range(args.repetitions):
                    order = (
                        ("nag", "learned_nag")
                        if repetition % 2 == 0
                        else ("learned_nag", "nag")
                    )
                    for solver in order:
                        started = time.perf_counter_ns()
                        if solver == "nag":
                            _run_nag(
                                batch,
                                horizon=args.timing_horizon,
                                smoothness=smoothness,
                            )
                        else:
                            _run_learned_nag(
                                batch,
                                horizon=args.timing_horizon,
                                smoothness=smoothness,
                                model=model,
                                normalize_features=normalize_features,
                            )
                        elapsed = (time.perf_counter_ns() - started) * 1e-9
                        records.append(
                            {
                                "task_index": task_index,
                                "repetition": repetition,
                                "solver": solver,
                                "horizon": args.timing_horizon,
                                "solve_seconds": elapsed,
                                "seconds_per_iteration": elapsed
                                / args.timing_horizon,
                            }
                        )
    finally:
        if gc_was_enabled:
            gc.enable()
    summary = summarize_runtime(records, evaluation)
    summary.update(
        {
            "checkpoint": str(args.checkpoint),
            "evaluation_summary": str(evaluation_summary),
            "split": args.split,
            "task_indices": list(indices),
            "timing_horizon": args.timing_horizon,
            "repetitions_per_task": args.repetitions,
            "threads": args.threads,
            "batch_size": 1,
            "sample_count_per_gradient": int(family.features.shape[0]),
            "dimension": family.features.shape[1],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "test_split_used": args.split == "test",
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    _plot(summary, output_dir / "wall_clock_speedup_by_tolerance.png")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Runtime artifacts: {output_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

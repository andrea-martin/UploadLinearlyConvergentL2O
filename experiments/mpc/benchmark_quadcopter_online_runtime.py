"""Benchmark batch-size-one MPC quality against measured online solve time."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import platform
import sys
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
import scipy
import torch

from experiments.mpc.evaluate_quadcopter_closed_loop import (
    _build_model,
    parse_budgets,
)
from l2o.baselines import ReusableOSQPMPCSolver
from l2o.evaluation import simulate_mpc_closed_loop, solve_box_qp_online
from l2o.models import (
    OptimizerFeatureScales,
    RecurrentAugmentation,
)
from l2o.rollouts import diagonal_preconditioned_step
from l2o.tasks import MPCBatch, build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DEFAULT_CHECKPOINT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/"
    "seed_86001/best.pt"
)
METHODS = (
    ("pgd", "PGD", "#1f77b4"),
    ("preconditioned_pgd", "Diagonal PGD", "#9467bd"),
    ("fista", "FISTA", "#ff7f0e"),
    ("learned", "Learned PGD", "#2ca02c"),
)
PLOT_GAP_FLOOR = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--baseline-budgets",
        type=parse_budgets,
        default=(1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300),
    )
    parser.add_argument(
        "--learned-budgets",
        type=parse_budgets,
        default=(1, 2, 5, 10, 20),
    )
    parser.add_argument("--qp-samples", type=int, default=64)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup-repetitions", type=int, default=3)
    parser.add_argument("--closed-loop-episodes", type=int, default=16)
    parser.add_argument("--control-horizon", type=int, default=30)
    parser.add_argument(
        "--target-learned-budgets",
        type=parse_budgets,
        default=(5, 10, 20),
        help="Learned-PGD budgets whose median times define matched-time targets.",
    )
    parser.add_argument(
        "--initializations",
        choices=("cold", "warm", "both"),
        default="both",
    )
    return parser.parse_args()


def stratified_indices(total: int, count: int) -> np.ndarray:
    """Choose deterministic indices spanning the complete ordered dataset."""

    if total <= 0 or count <= 0:
        raise ValueError("total and count must be positive.")
    if count > total:
        raise ValueError("count cannot exceed total.")
    return np.linspace(0, total - 1, num=count, dtype=np.int64)


def select_budget_for_time(
    rows: list[dict[str, Any]],
    *,
    method: str,
    initialization: str,
    target_seconds: float,
) -> int:
    """Select the largest measured budget whose median time meets a target."""

    eligible = [
        int(row["iterations"])
        for row in rows
        if row["method"] == method
        and row["initialization"] == initialization
        and float(row["median_time_seconds"]) <= target_seconds
    ]
    return max(eligible, default=0)


def _objective(
    control: torch.Tensor,
    *,
    hessian: torch.Tensor,
    linear_term: torch.Tensor,
    constant_term: torch.Tensor,
) -> torch.Tensor:
    return (
        0.5 * control.mT @ hessian @ control
        + linear_term.mT @ control
    ).reshape(1) + constant_term.reshape(1)


def solve_torch_box_qp(
    *,
    method: str,
    iterations: int,
    hessian: torch.Tensor,
    linear_term: torch.Tensor,
    constant_term: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    initial_control: torch.Tensor,
    scalar_step: torch.Tensor,
    diagonal_step: torch.Tensor,
    model: RecurrentAugmentation | None,
    feature_scales: OptimizerFeatureScales | None,
) -> torch.Tensor:
    """Lean solver kernel with no history allocation or diagnostic metrics."""

    if method not in {item[0] for item in METHODS}:
        raise ValueError(f"Unsupported method '{method}'.")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative.")
    if method in {"pgd", "learned"}:
        return solve_box_qp_online(
            method=method,
            iterations=iterations,
            hessian=hessian,
            linear_term=linear_term,
            constant_term=constant_term if method == "learned" else None,
            lower=lower,
            upper=upper,
            initial_control=initial_control,
            step_size=scalar_step,
            model=model if method == "learned" else None,
            feature_scales=feature_scales if method == "learned" else None,
        )
    current = torch.maximum(torch.minimum(initial_control, upper), lower)
    if method == "fista":
        extrapolated = current
        momentum_scale = current.new_ones(())
    for _ in range(iterations):
        evaluation_point = extrapolated if method == "fista" else current
        gradient = hessian @ evaluation_point + linear_term
        if method == "preconditioned_pgd":
            candidate = current - diagonal_step * gradient
        else:
            candidate = evaluation_point - scalar_step * gradient
        next_control = torch.maximum(torch.minimum(candidate, upper), lower)
        if method == "fista":
            next_scale = 0.5 * (
                1.0 + torch.sqrt(1.0 + 4.0 * momentum_scale.square())
            )
            extrapolated = next_control + (
                (momentum_scale - 1.0)
                / next_scale
                * (next_control - current)
            )
            momentum_scale = next_scale
        current = next_control
    return current


def _initial_control(
    dataset,
    *,
    flat_index: int,
    initialization: str,
) -> torch.Tensor:
    episode, control_time = dataset.episode_and_time(flat_index)
    if initialization == "cold" or control_time == 0:
        return dataset.qp_states.new_zeros(
            1, dataset.problem.control_dimension, 1
        )
    previous = dataset.optimal_controls[episode, control_time - 1][None]
    return dataset.problem.shift_control_sequence(previous)


def _aggregate_timing_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    keys = sorted(
        {
            (
                str(record["initialization"]),
                str(record["method"]),
                int(record["iterations"]),
            )
            for record in records
        }
    )
    for initialization, method, iterations in keys:
        selected = [
            record
            for record in records
            if record["initialization"] == initialization
            and record["method"] == method
            and int(record["iterations"]) == iterations
        ]
        times = np.asarray(
            [record["time_seconds"] for record in selected], dtype=np.float64
        )
        gaps_by_qp: dict[int, float] = {}
        for record in selected:
            gaps_by_qp[int(record["qp_index"])] = float(
                record["normalized_objective_gap"]
            )
        gaps = np.asarray(list(gaps_by_qp.values()), dtype=np.float64)
        rows.append(
            {
                "initialization": initialization,
                "method": method,
                "iterations": iterations,
                "measurements": int(times.size),
                "number_of_qps": int(gaps.size),
                "median_time_seconds": float(np.median(times)),
                "time_q25_seconds": float(np.quantile(times, 0.25)),
                "time_q75_seconds": float(np.quantile(times, 0.75)),
                "median_normalized_objective_gap": float(np.median(gaps)),
                "mean_normalized_objective_gap": float(np.mean(gaps)),
                "fraction_gap_below_1e-1": float(np.mean(gaps <= 1e-1)),
                "fraction_gap_below_1e-2": float(np.mean(gaps <= 1e-2)),
                "fraction_gap_below_1e-3": float(np.mean(gaps <= 1e-3)),
            }
        )
    return rows


def _benchmark_qps(
    *,
    dataset,
    indices: np.ndarray,
    initializations: tuple[str, ...],
    budgets_by_method: dict[str, tuple[int, ...]],
    repetitions: int,
    warmup_repetitions: int,
    model: RecurrentAugmentation,
    feature_scales: OptimizerFeatureScales,
) -> tuple[list[dict[str, Any]], float]:
    problem = dataset.problem
    hessian = problem.condensed_hessian
    lower = problem.lower_bound[None, :, None]
    upper = problem.upper_bound[None, :, None]
    scalar_step = 1.0 / problem.smoothness
    diagonal_step = diagonal_preconditioned_step(problem)[None, :, None]
    prepared: dict[int, dict[str, torch.Tensor | float]] = {}
    for flat_index in indices:
        episode, control_time = dataset.episode_and_time(int(flat_index))
        batch = MPCBatch(
            problem,
            dataset.qp_states[episode, control_time][None],
            dataset.reference_states[episode][None],
        )
        prepared[int(flat_index)] = {
            "linear_term": batch.linear_term.detach(),
            "constant_term": batch.constant_term.detach(),
            "optimal_objective": float(
                dataset.optimal_objectives[episode, control_time]
            ),
        }

    def torch_solve(
        method: str,
        iterations: int,
        flat_index: int,
        initialization: str,
    ) -> tuple[torch.Tensor, float]:
        item = prepared[flat_index]
        initial = _initial_control(
            dataset,
            flat_index=flat_index,
            initialization=initialization,
        )
        started = time.perf_counter_ns()
        control = solve_torch_box_qp(
            method=method,
            iterations=iterations,
            hessian=hessian,
            linear_term=item["linear_term"],
            constant_term=item["constant_term"],
            lower=lower,
            upper=upper,
            initial_control=initial,
            scalar_step=scalar_step,
            diagonal_step=diagonal_step,
            model=model,
            feature_scales=feature_scales,
        )
        elapsed = (time.perf_counter_ns() - started) * 1e-9
        return control, elapsed

    first_index = int(indices[0])
    with torch.no_grad():
        for initialization in initializations:
            for method, _, _ in METHODS:
                for budget in budgets_by_method[method]:
                    for _ in range(warmup_repetitions):
                        torch_solve(method, budget, first_index, initialization)

    records: list[dict[str, Any]] = []
    osqp_solver = ReusableOSQPMPCSolver(problem)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with torch.no_grad():
            for initialization in initializations:
                for flat_index_value in indices:
                    flat_index = int(flat_index_value)
                    item = prepared[flat_index]
                    initial = _initial_control(
                        dataset,
                        flat_index=flat_index,
                        initialization=initialization,
                    )
                    initial_objective = float(
                        _objective(
                            initial,
                            hessian=hessian,
                            linear_term=item["linear_term"],
                            constant_term=item["constant_term"],
                        )
                    )
                    optimum = float(item["optimal_objective"])
                    denominator = max(
                        initial_objective - optimum,
                        torch.finfo(hessian.dtype).eps,
                    )
                    for method, _, _ in METHODS:
                        for budget in budgets_by_method[method]:
                            final_control = None
                            for repetition in range(repetitions):
                                final_control, elapsed = torch_solve(
                                    method,
                                    budget,
                                    flat_index,
                                    initialization,
                                )
                                objective = float(
                                    _objective(
                                        final_control,
                                        hessian=hessian,
                                        linear_term=item["linear_term"],
                                        constant_term=item["constant_term"],
                                    )
                                )
                                records.append(
                                    {
                                        "initialization": initialization,
                                        "method": method,
                                        "iterations": budget,
                                        "qp_index": flat_index,
                                        "repetition": repetition,
                                        "time_seconds": elapsed,
                                        "objective": objective,
                                        "optimal_objective": optimum,
                                        "normalized_objective_gap": max(
                                            objective - optimum, 0.0
                                        )
                                        / denominator,
                                    }
                                )
                    linear_numpy = (
                        item["linear_term"].squeeze().cpu().numpy()
                    )
                    initial_numpy = initial.squeeze().cpu().numpy()
                    for _ in range(warmup_repetitions):
                        osqp_solver.solve(
                            linear_numpy,
                            initial_control=initial_numpy,
                        )
                    for repetition in range(repetitions):
                        result = osqp_solver.solve(
                            linear_numpy,
                            initial_control=initial_numpy,
                        )
                        control = torch.as_tensor(
                            result.control,
                            dtype=hessian.dtype,
                        ).reshape(1, -1, 1)
                        objective = float(
                            _objective(
                                control,
                                hessian=hessian,
                                linear_term=item["linear_term"],
                                constant_term=item["constant_term"],
                            )
                        )
                        records.append(
                            {
                                "initialization": initialization,
                                "method": "osqp",
                                "iterations": -1,
                                "osqp_iterations": result.iterations,
                                "qp_index": flat_index,
                                "repetition": repetition,
                                "time_seconds": result.wall_time_seconds,
                                "objective": objective,
                                "optimal_objective": optimum,
                                "normalized_objective_gap": max(
                                    objective - optimum, 0.0
                                )
                                / denominator,
                                "osqp_internal_run_time_seconds": (
                                    result.internal_run_time_seconds
                                ),
                            }
                        )
    finally:
        if gc_was_enabled:
            gc.enable()
    return records, osqp_solver.setup_time_seconds


def _matched_time_closed_loop(
    *,
    dataset,
    payload: dict[str, Any],
    timing_rows: list[dict[str, Any]],
    initializations: tuple[str, ...],
    target_learned_budgets: tuple[int, ...],
    episodes: int,
    control_horizon: int,
    model: RecurrentAugmentation,
    feature_scales: OptimizerFeatureScales,
) -> dict[str, Any]:
    tensors = payload["tensors"]
    problem = dataset.problem
    initial_state = tensors["initial_states"][:episodes].to(problem.dynamics)
    disturbances = tensors["disturbances"][:episodes, :control_horizon].to(
        problem.dynamics
    )
    reference = dataset.reference_states[:episodes, None].expand(
        -1, control_horizon + problem.horizon, -1, -1
    )
    with torch.no_grad():
        osqp = simulate_mpc_closed_loop(
            problem,
            initial_state=initial_state,
            disturbances=disturbances,
            optimization_budget=None,
            reference_trajectory=reference,
            solver="osqp",
        )
    osqp_cost = float(osqp.total_cost.mean())
    output: dict[str, Any] = {
        "number_of_episodes": episodes,
        "control_horizon": control_horizon,
        "osqp_mean_closed_loop_cost": osqp_cost,
        "target_definition": (
            "Median batch-size-one learned-PGD solve time at the declared "
            "learned iteration budget. Each competing first-order method uses "
            "its largest measured discrete budget not exceeding that time."
        ),
        "by_initialization": {},
    }
    for initialization in initializations:
        warm_start = initialization == "warm"
        learned_times = {
            int(row["iterations"]): float(row["median_time_seconds"])
            for row in timing_rows
            if row["initialization"] == initialization
            and row["method"] == "learned"
        }
        target_rows = []
        for learned_budget in target_learned_budgets:
            target_seconds = learned_times[learned_budget]
            row: dict[str, Any] = {
                "learned_reference_budget": learned_budget,
                "target_time_seconds": target_seconds,
                "methods": {},
            }
            for method, _, _ in METHODS:
                budget = (
                    learned_budget
                    if method == "learned"
                    else select_budget_for_time(
                        timing_rows,
                        method=method,
                        initialization=initialization,
                        target_seconds=target_seconds,
                    )
                )
                solver = "pgd" if method == "learned" else method
                with torch.no_grad():
                    result = simulate_mpc_closed_loop(
                        problem,
                        initial_state=initial_state,
                        disturbances=disturbances,
                        optimization_budget=budget,
                        reference_trajectory=reference,
                        model=model if method == "learned" else None,
                        normalize_features=False,
                        feature_scales=(
                            feature_scales if method == "learned" else None
                        ),
                        warm_start=warm_start,
                        solver=solver,
                    )
                mean_cost = float(result.total_cost.mean())
                row["methods"][method] = {
                    "selected_iterations": budget,
                    "mean_closed_loop_cost": mean_cost,
                    "cost_over_osqp": mean_cost / osqp_cost,
                    "maximum_input_violation": float(
                        result.maximum_planned_input_violation.max()
                    ),
                }
            osqp_rows = [
                timing_row
                for timing_row in timing_rows
                if timing_row["initialization"] == initialization
                and timing_row["method"] == "osqp"
            ]
            osqp_time = float(
                np.median(
                    [item["median_time_seconds"] for item in osqp_rows]
                )
            )
            row["osqp"] = {
                "median_time_seconds": osqp_time,
                "fits_target_time": osqp_time <= target_seconds,
                "cost_over_osqp": 1.0,
            }
            target_rows.append(row)
        output["by_initialization"][initialization] = target_rows
    return output


def _plot_runtime_quality(
    *,
    rows: list[dict[str, Any]],
    initializations: tuple[str, ...],
    target_learned_budgets: tuple[int, ...],
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        1, len(initializations), figsize=(6.2 * len(initializations), 4.8), squeeze=False
    )
    for axis, initialization in zip(axes[0], initializations, strict=True):
        learned_target_times = {
            int(row["iterations"]): float(row["median_time_seconds"])
            for row in rows
            if row["initialization"] == initialization
            and row["method"] == "learned"
            and int(row["iterations"]) in target_learned_budgets
        }
        for method, label, color in METHODS:
            selected = sorted(
                (
                    row
                    for row in rows
                    if row["initialization"] == initialization
                    and row["method"] == method
                ),
                key=lambda row: int(row["iterations"]),
            )
            axis.loglog(
                [1e3 * float(row["median_time_seconds"]) for row in selected],
                [
                    max(
                        float(row["median_normalized_objective_gap"]),
                        PLOT_GAP_FLOOR,
                    )
                    for row in selected
                ],
                marker="o",
                color=color,
                label=label,
            )
            annotated_budgets = (
                set(target_learned_budgets) if method == "learned" else set()
            )
            for row in selected:
                if int(row["iterations"]) not in annotated_budgets:
                    continue
                axis.annotate(
                    f"k={row['iterations']}",
                    (
                        1e3 * float(row["median_time_seconds"]),
                        max(
                            float(row["median_normalized_objective_gap"]),
                            PLOT_GAP_FLOOR,
                        ),
                    ),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        osqp_rows = [
            row
            for row in rows
            if row["initialization"] == initialization
            and row["method"] == "osqp"
        ]
        axis.scatter(
            1e3 * float(np.median([row["median_time_seconds"] for row in osqp_rows])),
            max(
                float(
                    np.median(
                        [row["median_normalized_objective_gap"] for row in osqp_rows]
                    )
                ),
                PLOT_GAP_FLOOR,
            ),
            marker="*",
            s=120,
            color="black",
            label="Cached OSQP",
        )
        axis.set_title(f"{initialization.capitalize()} initialization")
        axis.set_xlabel("Median online solve time [ms]")
        axis.set_ylabel("Median normalized objective gap")
        for target_seconds in learned_target_times.values():
            axis.axvline(
                1e3 * target_seconds,
                color="gray",
                linestyle=":",
                linewidth=0.8,
                alpha=0.6,
            )
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Batch-size-one quadcopter QP: quality versus measured CPU time")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_matched_time_closed_loop(
    *,
    summary: dict[str, Any],
    initializations: tuple[str, ...],
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        1,
        len(initializations),
        figsize=(6.2 * len(initializations), 4.8),
        squeeze=False,
        sharey=True,
    )
    for axis, initialization in zip(axes[0], initializations, strict=True):
        target_rows = summary["by_initialization"][initialization]
        target_ms = [1e3 * row["target_time_seconds"] for row in target_rows]
        for method, label, color in METHODS:
            values = [row["methods"][method]["cost_over_osqp"] for row in target_rows]
            axis.plot(target_ms, values, marker="o", color=color, label=label)
            vertical_offset = {
                "pgd": -12,
                "preconditioned_pgd": 6,
                "fista": -1,
                "learned": 12,
            }[method]
            for time_ms, value, row in zip(
                target_ms, values, target_rows, strict=True
            ):
                iterations = row["methods"][method]["selected_iterations"]
                axis.annotate(
                    f"k={iterations}",
                    (time_ms, value),
                    fontsize=7,
                    xytext=(3, vertical_offset),
                    textcoords="offset points",
                )
        axis.axhline(1.0, color="black", linestyle="--", label="OSQP reference")
        axis.set_title(f"{initialization.capitalize()} initialization")
        axis.set_xlabel("Matched median online time [ms]")
        axis.set_ylabel("Mean closed-loop cost / OSQP")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Closed-loop performance at matched measured solve time")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_benchmark(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    if min(
        args.qp_samples,
        args.repetitions,
        args.closed_loop_episodes,
        args.control_horizon,
    ) <= 0:
        raise ValueError("Sample, repetition, episode, and horizon counts must be positive.")
    if args.warmup_repetitions < 0:
        raise ValueError("warmup_repetitions must be nonnegative.")
    if not set(args.target_learned_budgets).issubset(args.learned_budgets):
        raise ValueError(
            "target_learned_budgets must be included in learned_budgets."
        )
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    scaling = config.get("feature_scaling")
    if not isinstance(scaling, dict) or scaling.get("mode") != "fixed_training_quantile":
        raise ValueError("Checkpoint does not contain fixed training feature scales.")
    feature_scales = OptimizerFeatureScales.from_dict(scaling["scales"])
    problem = build_quadcopter_mpc_benchmark(
        horizon=int(config["task"]["prediction_horizon"]),
        dtype=torch.float64,
    ).problem
    dataset_dir = args.dataset_dir or Path(config["task"]["dataset_dir"])
    dataset, payload = load_rollout_dataset(
        dataset_dir / "validation.pt",
        problem=problem,
    )
    if args.qp_samples > len(dataset):
        raise ValueError("qp_samples exceeds the validation dataset size.")
    if args.closed_loop_episodes > dataset.episode_count:
        raise ValueError("closed_loop_episodes exceeds the validation split.")
    if args.control_horizon > dataset.control_horizon:
        raise ValueError("control_horizon exceeds the saved rollout horizon.")
    model = _build_model(checkpoint, problem.control_dimension)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    initializations = (
        ("cold", "warm")
        if args.initializations == "both"
        else (args.initializations,)
    )
    indices = stratified_indices(len(dataset), args.qp_samples)
    budgets_by_method = {
        method: (
            args.learned_budgets
            if method == "learned"
            else args.baseline_budgets
        )
        for method, _, _ in METHODS
    }
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        records, osqp_setup_time = _benchmark_qps(
            dataset=dataset,
            indices=indices,
            initializations=initializations,
            budgets_by_method=budgets_by_method,
            repetitions=args.repetitions,
            warmup_repetitions=args.warmup_repetitions,
            model=model,
            feature_scales=feature_scales,
        )
        timing_rows = _aggregate_timing_records(records)
        closed_loop = _matched_time_closed_loop(
            dataset=dataset,
            payload=payload,
            timing_rows=timing_rows,
            initializations=initializations,
            target_learned_budgets=args.target_learned_budgets,
            episodes=args.closed_loop_episodes,
            control_horizon=args.control_horizon,
            model=model,
            feature_scales=feature_scales,
        )
    finally:
        torch.set_num_threads(previous_threads)

    output_dir = args.output_dir or args.checkpoint.parent / "validation_online_timing"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "timing_records.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        fieldnames = sorted({key for record in records for key in record})
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    summary: dict[str, Any] = {
        "evaluation_split": "validation",
        "test_split_used": False,
        "checkpoint": str(args.checkpoint),
        "dataset_directory": str(dataset_dir),
        "batch_size": 1,
        "torch_threads": 1,
        "timing_boundary": (
            "State-dependent condensed QP assembly is excluded. Timed PyTorch "
            "regions include initialization handling and optimizer iterations, "
            "but exclude objective evaluation for reporting. OSQP timing includes "
            "q update, explicit primal/dual initialization, and solve; constant "
            "workspace setup/factorization is reported separately."
        ),
        "warm_start_definition": (
            "Solve-level warm starts use the shifted previous converged OSQP plan "
            "for every method, ensuring a common paired initialization. Matched-time "
            "closed-loop evaluations use each method's own shifted previous plan."
        ),
        "qp_sampling": "deterministic evenly spaced indices over complete validation episodes",
        "qp_indices": indices.tolist(),
        "baseline_budgets": list(args.baseline_budgets),
        "learned_budgets": list(args.learned_budgets),
        "target_learned_budgets": list(args.target_learned_budgets),
        "repetitions": args.repetitions,
        "warmup_repetitions": args.warmup_repetitions,
        "osqp_setup_time_seconds": osqp_setup_time,
        "timing_results": timing_rows,
        "matched_time_closed_loop": closed_loop,
        "software_and_hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "scipy": scipy.__version__,
        },
    }
    try:
        import osqp

        summary["software_and_hardware"]["osqp"] = osqp.__version__
    except (ImportError, AttributeError):
        summary["software_and_hardware"]["osqp"] = "unknown"
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    _plot_runtime_quality(
        rows=timing_rows,
        initializations=initializations,
        target_learned_budgets=args.target_learned_budgets,
        path=output_dir / "objective_gap_vs_time.png",
    )
    _plot_matched_time_closed_loop(
        summary=closed_loop,
        initializations=initializations,
        path=output_dir / "closed_loop_cost_vs_time.png",
    )
    return output_dir, summary


def main() -> None:
    output_dir, summary = run_benchmark(parse_args())
    print("Initialization | target [ms] | PGD | Diag PGD | FISTA | Learned")
    print("---------------+-------------+-----+----------+-------+--------")
    for initialization, rows in summary["matched_time_closed_loop"][
        "by_initialization"
    ].items():
        for row in rows:
            methods = row["methods"]
            print(
                f"{initialization:14s} | "
                f"{1e3 * row['target_time_seconds']:11.3f} | "
                f"{methods['pgd']['cost_over_osqp']:3.2f} | "
                f"{methods['preconditioned_pgd']['cost_over_osqp']:8.2f} | "
                f"{methods['fista']['cost_over_osqp']:5.2f} | "
                f"{methods['learned']['cost_over_osqp']:6.2f}"
            )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

"""Profile how L2 regularization changes the difficulty of MNIST NAG tasks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

_matplotlib_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.logistic.benchmark_gradient_cost import ensure_mnist_files
from l2o.tasks import (
    BatchedLogisticTask,
    MNISTBalancedPartitionFamily,
    build_mnist_balanced_partition_family,
    read_mnist_images,
    read_mnist_labels,
    solve_logistic_with_lbfgs,
)


DEFAULT_REGULARIZATIONS = (1e-2, 3e-3, 1e-3, 3e-4)
DEFAULT_BUDGETS = (0, 10, 20, 40, 80, 160, 320, 500)


def _positive_floats(value: str) -> tuple[float, ...]:
    values = tuple(dict.fromkeys(float(item.strip()) for item in value.split(",")))
    if not values or any(not math.isfinite(item) or item <= 0 for item in values):
        raise argparse.ArgumentTypeError("Expected comma-separated positive floats.")
    return values


def _nonnegative_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(sorted(set(int(item.strip()) for item in value.split(","))))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected comma-separated nonnegative integers."
        ) from error
    if not values or values[0] < 0:
        raise argparse.ArgumentTypeError(
            "Expected comma-separated nonnegative integers."
        )
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("outputs/logistic/mnist_partition_benchmark/seed_92001"),
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/logistic/mnist_regularization_sweep/seed_92001"),
    )
    parser.add_argument(
        "--regularizations",
        type=_positive_floats,
        default=DEFAULT_REGULARIZATIONS,
    )
    parser.add_argument("--budgets", type=_nonnegative_ints, default=DEFAULT_BUDGETS)
    parser.add_argument("--training-tasks", type=int, default=16)
    parser.add_argument("--oracle-max-iterations", type=int, default=1_000)
    parser.add_argument("--oracle-gradient-tolerance", type=float, default=1e-9)
    parser.add_argument("--selection-budget", type=int, default=40)
    parser.add_argument("--selection-minimum-gap", type=float, default=1e-1)
    parser.add_argument("--selection-terminal-gap", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--download", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def nag_objectives_at_budgets(
    batch: BatchedLogisticTask,
    *,
    smoothness: float,
    budgets: tuple[int, ...],
) -> torch.Tensor:
    """Return task objectives at selected NAG budgets without dense recording."""

    if not budgets or tuple(sorted(set(budgets))) != budgets or budgets[0] < 0:
        raise ValueError("budgets must be sorted, unique, and nonnegative.")
    if not math.isfinite(smoothness) or smoothness < batch.l2_regularization:
        raise ValueError("smoothness must be finite and at least strong convexity.")
    step = batch.features.new_tensor(1.0 / smoothness)
    root_l = batch.features.new_tensor(smoothness).sqrt()
    root_mu = batch.features.new_tensor(batch.l2_regularization).sqrt()
    momentum = (root_l - root_mu) / (root_l + root_mu)
    current = batch.initial_parameters()
    previous = current.clone()
    requested = set(budgets)
    objectives: dict[int, torch.Tensor] = {}
    if 0 in requested:
        objectives[0] = batch.objective(current)
    with torch.inference_mode():
        for iteration in range(1, budgets[-1] + 1):
            extrapolated = current + momentum * (current - previous)
            _, gradient = batch.objective_and_gradient(extrapolated)
            previous, current = current, extrapolated - step * gradient
            if iteration in requested:
                objectives[iteration] = batch.objective(current)
    return torch.stack([objectives[budget] for budget in budgets])


def select_regularization(
    profiles: list[dict[str, Any]],
    *,
    selection_budget: int,
    minimum_gap: float,
    terminal_gap: float,
) -> float | None:
    """Select the largest lambda meeting predeclared difficulty criteria."""

    eligible = []
    for profile in profiles:
        gaps = {
            int(row["iterations"]): float(row["mean_normalized_gap"])
            for row in profile["budgets"]
        }
        terminal_iteration = max(gaps)
        if (
            selection_budget in gaps
            and gaps[selection_budget] >= minimum_gap
            and gaps[terminal_iteration] <= terminal_gap
        ):
            eligible.append(float(profile["l2_regularization"]))
    return max(eligible) if eligible else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(profiles: list[dict[str, Any]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    colors = plt.cm.viridis(np.linspace(0.08, 0.9, len(profiles)))
    for profile, color in zip(profiles, colors, strict=True):
        budgets = np.asarray([row["iterations"] for row in profile["budgets"]])
        mean = np.asarray([row["mean_normalized_gap"] for row in profile["budgets"]])
        lower = np.asarray([row["q10_normalized_gap"] for row in profile["budgets"]])
        upper = np.asarray([row["q90_normalized_gap"] for row in profile["budgets"]])
        label = (
            rf"$\lambda={profile['l2_regularization']:.0e}$, "
            rf"$\kappa\leq {profile['condition_number_upper_bound']:.0f}$"
        )
        axis.semilogy(budgets, np.maximum(mean, 1e-14), marker="o", color=color, label=label)
        axis.fill_between(
            budgets,
            np.maximum(lower, 1e-14),
            np.maximum(upper, 1e-14),
            color=color,
            alpha=0.12,
        )
    axis.set_xlabel("NAG iterations")
    axis.set_ylabel("Normalized objective gap")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if min(args.training_tasks, args.oracle_max_iterations, args.threads) <= 0:
        raise ValueError("Task, iteration, and thread counts must be positive.")
    if args.oracle_gradient_tolerance <= 0:
        raise ValueError("Oracle gradient tolerance must be positive.")
    if args.selection_budget not in args.budgets:
        raise ValueError("selection-budget must be one of the requested budgets.")
    if args.selection_minimum_gap <= 0 or args.selection_terminal_gap <= 0:
        raise ValueError("Selection gaps must be positive.")
    torch.set_num_threads(args.threads)
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    train_manifest = benchmark["splits"]["train"]
    if args.training_tasks > len(train_manifest):
        raise ValueError("training-tasks exceeds the fixed training split.")
    task_indices = tuple(
        int(item["index"]) for item in train_manifest[: args.training_tasks]
    )
    sample_count = int(benchmark["task_family"]["sample_count_per_task"])
    files = ensure_mnist_files(args.data_dir, download=args.download)
    images = read_mnist_images(files["train-images-idx3-ubyte.gz"])
    digits = read_mnist_labels(files["train-labels-idx1-ubyte.gz"])
    base_family = build_mnist_balanced_partition_family(
        images=images,
        digits=digits,
        sample_count=sample_count,
        l2_regularization=args.regularizations[0],
    )
    gram_largest = float(benchmark["spectral_constants"]["gram_largest_eigenvalue"])
    reference_initializations: dict[int, torch.Tensor] = {}
    profiles: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    oracle_payload: dict[str, dict[str, torch.Tensor]] = {}

    # Descending lambda makes the preceding, more regularized solution a useful
    # initialization while leaving every reference criterion unchanged.
    regularizations = tuple(sorted(args.regularizations, reverse=True))
    for regularization in regularizations:
        family = MNISTBalancedPartitionFamily(
            features=base_family.features,
            digits=base_family.digits,
            l2_regularization=regularization,
            partitions=base_family.partitions,
        )
        smoothness = regularization + 0.25 * gram_largest
        condition_number = smoothness / regularization
        print(
            f"lambda={regularization:.1e}: solving {len(task_indices)} training oracles "
            f"(kappa <= {condition_number:.1f})...",
            flush=True,
        )
        optimal_objectives = []
        optimal_parameters = []
        for position, task_index in enumerate(task_indices, start=1):
            solution = solve_logistic_with_lbfgs(
                family.task(task_index),
                initial_parameters=reference_initializations.get(task_index),
                max_iterations=args.oracle_max_iterations,
                gradient_tolerance=args.oracle_gradient_tolerance,
            )
            reference_initializations[task_index] = solution.parameters
            optimal_objectives.append(solution.objective)
            optimal_parameters.append(solution.parameters)
            oracle_rows.append(
                {
                    "l2_regularization": regularization,
                    "task_index": task_index,
                    "task_identifier": family.identifier(task_index),
                    "iterations": solution.iterations,
                    "function_evaluations": solution.function_evaluations,
                    "optimal_objective": float(solution.objective),
                    "gradient_norm": float(solution.gradient_norm),
                    "objective_error_upper_bound": float(
                        solution.objective_error_upper_bound
                    ),
                    "scipy_success": solution.scipy_success,
                    "scipy_message": solution.scipy_message,
                }
            )
            print(f"  oracle {position}/{len(task_indices)}", end="\r", flush=True)
        print(" " * 32, end="\r", flush=True)
        optimal = torch.stack(optimal_objectives)
        batch = family.batch(list(task_indices))
        objective_values = nag_objectives_at_budgets(
            batch,
            smoothness=smoothness,
            budgets=args.budgets,
        )
        initial_gap = objective_values[0] - optimal
        if torch.any(initial_gap <= 0):
            raise RuntimeError("An oracle objective is not below the cold-start objective.")
        normalized_gaps = torch.clamp(
            (objective_values - optimal.unsqueeze(0)) / initial_gap.unsqueeze(0),
            min=0.0,
        )
        budget_rows = []
        for budget_position, budget in enumerate(args.budgets):
            gaps = normalized_gaps[budget_position].numpy()
            budget_row = {
                "iterations": budget,
                "mean_normalized_gap": float(gaps.mean()),
                "median_normalized_gap": float(np.median(gaps)),
                "q10_normalized_gap": float(np.quantile(gaps, 0.1)),
                "q90_normalized_gap": float(np.quantile(gaps, 0.9)),
                "maximum_normalized_gap": float(gaps.max()),
            }
            budget_rows.append(budget_row)
            for task_position, task_index in enumerate(task_indices):
                trajectory_rows.append(
                    {
                        "l2_regularization": regularization,
                        "condition_number_upper_bound": condition_number,
                        "task_index": task_index,
                        "task_identifier": family.identifier(task_index),
                        "iterations": budget,
                        "objective": float(objective_values[budget_position, task_position]),
                        "optimal_objective": float(optimal[task_position]),
                        "normalized_objective_gap": float(
                            normalized_gaps[budget_position, task_position]
                        ),
                    }
                )
        profiles.append(
            {
                "l2_regularization": regularization,
                "strong_convexity": regularization,
                "smoothness": smoothness,
                "condition_number_upper_bound": condition_number,
                "maximum_oracle_gradient_norm": max(
                    float(row["gradient_norm"])
                    for row in oracle_rows
                    if row["l2_regularization"] == regularization
                ),
                "maximum_oracle_objective_error_upper_bound": max(
                    float(row["objective_error_upper_bound"])
                    for row in oracle_rows
                    if row["l2_regularization"] == regularization
                ),
                "budgets": budget_rows,
            }
        )
        oracle_payload[f"{regularization:.12g}"] = {
            "parameters": torch.stack(optimal_parameters),
            "objectives": optimal,
        }
        print(
            f"lambda={regularization:.1e}: gap@{args.selection_budget}="
            f"{next(row['mean_normalized_gap'] for row in budget_rows if row['iterations'] == args.selection_budget):.3e}, "
            f"gap@{args.budgets[-1]}={budget_rows[-1]['mean_normalized_gap']:.3e}",
            flush=True,
        )

    recommendation = select_regularization(
        profiles,
        selection_budget=args.selection_budget,
        minimum_gap=args.selection_minimum_gap,
        terminal_gap=args.selection_terminal_gap,
    )
    summary = {
        "diagnostic_scope": (
            "Learning-free NAG difficulty sweep on a fixed prefix of the training "
            "split; validation and test tasks were not evaluated."
        ),
        "sample_count_per_task": sample_count,
        "dimension": int(base_family.features.shape[1]),
        "split_seed": int(benchmark["splits"]["seed"]),
        "training_task_indices": list(task_indices),
        "gram_largest_eigenvalue": gram_largest,
        "budgets": list(args.budgets),
        "profiles": profiles,
        "selection_rule": {
            "description": (
                "Largest lambda whose mean normalized NAG gap is at least the "
                "minimum at the selection budget and at most the terminal "
                "threshold at the largest budget."
            ),
            "selection_budget": args.selection_budget,
            "minimum_gap_at_selection_budget": args.selection_minimum_gap,
            "maximum_gap_at_terminal_budget": args.selection_terminal_gap,
            "recommended_l2_regularization": recommendation,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "oracle_summary.csv", oracle_rows)
    _write_csv(args.output_dir / "nag_trajectories.csv", trajectory_rows)
    torch.save(
        {
            "schema_version": 1,
            "task_indices": torch.tensor(task_indices, dtype=torch.long),
            "regularizations": torch.tensor(regularizations, dtype=torch.float64),
            "solutions": oracle_payload,
        },
        args.output_dir / "oracles.pt",
    )
    _plot(profiles, args.output_dir / "regularization_sweep.png")
    with (args.output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(f"Saved regularization diagnostic to {args.output_dir}", flush=True)
    print(f"Predeclared-rule recommendation: {recommendation}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

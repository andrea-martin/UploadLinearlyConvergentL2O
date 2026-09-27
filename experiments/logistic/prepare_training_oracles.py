"""Prepare high-accuracy references for a fixed logistic training-task prefix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from experiments.logistic.train_partition_smoke import load_family, split_indices
from l2o.tasks import solve_logistic_with_lbfgs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
        ),
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--training-tasks", type=int, default=24)
    parser.add_argument("--oracle-max-iterations", type=int, default=1_000)
    parser.add_argument("--oracle-gradient-tolerance", type=float, default=1e-9)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if min(args.training_tasks, args.oracle_max_iterations, args.threads) <= 0:
        raise ValueError("Task, iteration, and thread counts must be positive.")
    if args.oracle_gradient_tolerance <= 0:
        raise ValueError("oracle-gradient-tolerance must be positive.")
    with (args.benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    indices = split_indices(benchmark, "train")
    if args.training_tasks > len(indices):
        raise ValueError("training-tasks exceeds the fixed training split.")
    indices = indices[: args.training_tasks]
    output_dir = args.output_dir or args.benchmark_dir / f"training_oracles_{len(indices)}"
    torch.set_num_threads(args.threads)
    family = load_family(data_dir=args.data_dir, benchmark_summary=benchmark)
    rows = []
    parameters = []
    objectives = []
    gradient_norms = []
    error_bounds = []
    for position, task_index in enumerate(indices, start=1):
        print(
            f"Solving training oracle {position}/{len(indices)}: "
            f"{family.identifier(task_index)}",
            flush=True,
        )
        solution = solve_logistic_with_lbfgs(
            family.task(task_index),
            max_iterations=args.oracle_max_iterations,
            gradient_tolerance=args.oracle_gradient_tolerance,
        )
        parameters.append(solution.parameters.cpu())
        objectives.append(solution.objective.cpu())
        gradient_norms.append(solution.gradient_norm.cpu())
        error_bounds.append(solution.objective_error_upper_bound.cpu())
        rows.append(
            {
                "task_index": task_index,
                "task_identifier": family.identifier(task_index),
                "optimal_objective": float(solution.objective),
                "gradient_norm": float(solution.gradient_norm),
                "objective_error_upper_bound": float(
                    solution.objective_error_upper_bound
                ),
                "iterations": solution.iterations,
                "function_evaluations": solution.function_evaluations,
                "scipy_success": solution.scipy_success,
                "scipy_message": solution.scipy_message,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "benchmark_directory": str(args.benchmark_dir),
            "split": "train",
            "prefix_length": len(indices),
            "task_indices": torch.tensor(indices, dtype=torch.long),
            "parameters": torch.stack(parameters),
            "objectives": torch.stack(objectives),
            "gradient_norms": torch.stack(gradient_norms),
            "objective_error_upper_bounds": torch.stack(error_bounds),
        },
        output_dir / "oracles.pt",
    )
    _write_csv(output_dir / "oracle_summary.csv", rows)
    summary = {
        "benchmark_directory": str(args.benchmark_dir),
        "split": "train",
        "selection": "Fixed prefix of the benchmark training split.",
        "number_solved": len(indices),
        "task_indices": list(indices),
        "l2_regularization": float(family.l2_regularization),
        "maximum_gradient_norm": max(row["gradient_norm"] for row in rows),
        "maximum_objective_error_upper_bound": max(
            row["objective_error_upper_bound"] for row in rows
        ),
        "maximum_iterations": max(row["iterations"] for row in rows),
        "all_scipy_success": all(row["scipy_success"] for row in rows),
    }
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(f"Training-oracle artifacts: {output_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

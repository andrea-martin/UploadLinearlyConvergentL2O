"""Prepare balanced MNIST logistic tasks and high-accuracy references."""

from __future__ import annotations

import argparse
import csv
import json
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
    EVEN_DIGITS,
    build_mnist_balanced_partition_family,
    exact_logistic_spectral_constants,
    make_balanced_partition_splits,
    read_mnist_images,
    read_mnist_labels,
    solve_logistic_with_lbfgs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/logistic/mnist_partition_benchmark/seed_92001"),
    )
    parser.add_argument("--sample-count", type=int, default=60_000)
    parser.add_argument("--l2-regularization", type=float, default=1e-2)
    parser.add_argument("--split-seed", type=int, default=92_001)
    parser.add_argument("--train-tasks", type=int, default=88)
    parser.add_argument("--validation-tasks", type=int, default=19)
    parser.add_argument("--test-tasks", type=int, default=19)
    parser.add_argument(
        "--oracle-splits",
        choices=("validation", "test", "validation,test"),
        default="validation,test",
    )
    parser.add_argument("--oracle-max-iterations", type=int, default=500)
    parser.add_argument("--oracle-gradient-tolerance", type=float, default=1e-9)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--download", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_oracles(rows: list[dict[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    split_styles = {"validation": ("#1f77b4", "o"), "test": ("#d62728", "s")}
    for split_name, (color, marker) in split_styles.items():
        selected = [row for row in rows if row["split"] == split_name]
        if not selected:
            continue
        positions = np.arange(len(selected))
        axes[0].scatter(
            positions,
            [row["optimal_objective"] for row in selected],
            color=color,
            marker=marker,
            label=split_name,
        )
        axes[1].scatter(
            positions,
            [row["gradient_norm"] for row in selected],
            color=color,
            marker=marker,
            label=split_name,
        )
    axes[0].set_ylabel("Optimal objective")
    axes[1].set_ylabel("Reference gradient norm")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.set_xlabel("Task within split")
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if min(
        args.sample_count,
        args.train_tasks,
        args.validation_tasks,
        args.test_tasks,
        args.oracle_max_iterations,
        args.threads,
    ) <= 0:
        raise ValueError("Sample, task, iteration, and thread counts must be positive.")
    if args.l2_regularization <= 0 or args.oracle_gradient_tolerance <= 0:
        raise ValueError("Regularization and oracle tolerance must be positive.")
    torch.set_num_threads(args.threads)
    files = ensure_mnist_files(args.data_dir, download=args.download)
    images = read_mnist_images(files["train-images-idx3-ubyte.gz"])
    digits = read_mnist_labels(files["train-labels-idx1-ubyte.gz"])
    family = build_mnist_balanced_partition_family(
        images=images,
        digits=digits,
        sample_count=args.sample_count,
        l2_regularization=args.l2_regularization,
    )
    split = make_balanced_partition_splits(
        seed=args.split_seed,
        train_size=args.train_tasks,
        validation_size=args.validation_tasks,
        test_size=args.test_tasks,
    )
    print("Computing the exact feature-Gram largest eigenvalue...", flush=True)
    spectral = exact_logistic_spectral_constants(
        family.features,
        l2_regularization=args.l2_regularization,
    )

    requested_splits = tuple(args.oracle_splits.split(","))
    indices_by_split = {
        "validation": split.validation,
        "test": split.test,
    }
    rows: list[dict[str, Any]] = []
    parameters = []
    for split_name in requested_splits:
        for position, task_index in enumerate(indices_by_split[split_name], start=1):
            task = family.task(task_index)
            print(
                f"Solving {split_name} oracle {position}/"
                f"{len(indices_by_split[split_name])}: {family.identifier(task_index)}",
                flush=True,
            )
            solution = solve_logistic_with_lbfgs(
                task,
                max_iterations=args.oracle_max_iterations,
                gradient_tolerance=args.oracle_gradient_tolerance,
            )
            initial_objective = float(task.objective(task.features.new_zeros(task.dimension, 1)))
            rows.append(
                {
                    "split": split_name,
                    "task_index": task_index,
                    "task_identifier": family.identifier(task_index),
                    "positive_digits": "".join(
                        str(digit) for digit in family.partitions[task_index]
                    ),
                    "initial_objective": initial_objective,
                    "optimal_objective": float(solution.objective),
                    "initial_objective_gap": initial_objective
                    - float(solution.objective),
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
            parameters.append(solution.parameters.cpu())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "oracle_summary.csv", rows)
    _plot_oracles(rows, args.output_dir / "oracle_diagnostics.png")
    torch.save(
        {
            "schema_version": 1,
            "sample_count": args.sample_count,
            "l2_regularization": args.l2_regularization,
            "split_seed": args.split_seed,
            "task_indices": torch.tensor(
                [row["task_index"] for row in rows], dtype=torch.long
            ),
            "positive_digits": torch.tensor(
                [family.partitions[row["task_index"]] for row in rows],
                dtype=torch.uint8,
            ),
            "parameters": torch.stack(parameters),
            "objectives": torch.tensor(
                [row["optimal_objective"] for row in rows], dtype=torch.float64
            ),
            "gradient_norms": torch.tensor(
                [row["gradient_norm"] for row in rows], dtype=torch.float64
            ),
            "objective_error_upper_bounds": torch.tensor(
                [row["objective_error_upper_bound"] for row in rows],
                dtype=torch.float64,
            ),
        },
        args.output_dir / "oracles.pt",
    )

    def split_payload(indices: tuple[int, ...]) -> list[dict[str, Any]]:
        return [
            {
                "index": index,
                "identifier": family.identifier(index),
                "positive_digits": list(family.partitions[index]),
            }
            for index in indices
        ]

    even_odd_index = family.partitions.index(EVEN_DIGITS)
    summary = {
        "task_family": {
            "description": (
                "All five-versus-five MNIST digit partitions modulo global "
                "label reversal; features are shared and every parameter, "
                "including the intercept, is L2 regularized."
            ),
            "number_of_tasks": len(family),
            "sample_count_per_task": args.sample_count,
            "dimension": family.features.shape[1],
            "l2_regularization": args.l2_regularization,
        },
        "spectral_constants": {
            "strong_convexity": spectral.strong_convexity,
            "smoothness": spectral.smoothness,
            "gram_largest_eigenvalue": spectral.gram_largest_eigenvalue,
            "condition_number_upper_bound": spectral.condition_number,
        },
        "splits": {
            "seed": args.split_seed,
            "train": split_payload(split.train),
            "validation": split_payload(split.validation),
            "test": split_payload(split.test),
            "even_odd_test_index": even_odd_index,
        },
        "oracles": {
            "splits": list(requested_splits),
            "number_solved": len(rows),
            "maximum_gradient_norm": max(row["gradient_norm"] for row in rows),
            "maximum_objective_error_upper_bound": max(
                row["objective_error_upper_bound"] for row in rows
            ),
            "maximum_iterations": max(row["iterations"] for row in rows),
            "all_scipy_success": all(row["scipy_success"] for row in rows),
        },
    }
    with (args.output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(f"Prepared benchmark artifacts: {args.output_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

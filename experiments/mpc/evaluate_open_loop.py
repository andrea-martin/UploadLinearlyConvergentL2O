"""Compare PGD and augmented PGD on fixed unseen open-loop MPC tasks."""

from __future__ import annotations

import argparse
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

from experiments.mpc.train_smoke import build_loader
from l2o.models import RecurrentAugmentation
from l2o.reproducibility import seed_everything
from l2o.rollouts import rollout_augmented_pgd
from l2o.tasks import LinearMPCProblem
from l2o.training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to CHECKPOINT_PARENT/open_loop_evaluation.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Defaults to the optimizer horizon stored in the checkpoint.",
    )
    return parser.parse_args()


def _first_true(values: np.ndarray) -> int | None:
    indices = np.flatnonzero(values)
    return int(indices[0]) if indices.size else None


def summarize_open_loop(
    baseline_objective: np.ndarray,
    learned_objective: np.ndarray,
    baseline_residual: np.ndarray,
    learned_residual: np.ndarray,
    baseline_violation: np.ndarray,
    learned_violation: np.ndarray,
) -> dict:
    baseline_mean = baseline_objective.mean(axis=1)
    learned_mean = learned_objective.mean(axis=1)
    baseline_meta_loss = float(baseline_mean[1:].mean())
    learned_meta_loss = float(learned_mean[1:].mean())
    return {
        "number_of_tasks": int(baseline_objective.shape[1]),
        "horizon": int(baseline_objective.shape[0] - 1),
        "baseline_meta_loss": baseline_meta_loss,
        "learned_meta_loss": learned_meta_loss,
        "relative_meta_loss_change_percent": 100.0
        * (learned_meta_loss / baseline_meta_loss - 1.0),
        "baseline_terminal_mean_objective": float(baseline_mean[-1]),
        "learned_terminal_mean_objective": float(learned_mean[-1]),
        "baseline_terminal_mean_projected_gradient_residual": float(
            baseline_residual[-1].mean()
        ),
        "learned_terminal_mean_projected_gradient_residual": float(
            learned_residual[-1].mean()
        ),
        "baseline_maximum_constraint_violation": float(
            baseline_violation.max()
        ),
        "learned_maximum_constraint_violation": float(learned_violation.max()),
        "first_iteration_learned_mean_objective_exceeds_baseline": (
            None
            if (
                first_worse := _first_true(
                    learned_mean[1:] > baseline_mean[1:]
                )
            )
            is None
            else first_worse + 1
        ),
    }


def plot_open_loop(
    baseline_objective: np.ndarray,
    learned_objective: np.ndarray,
    baseline_residual: np.ndarray,
    learned_residual: np.ndarray,
    path: Path,
) -> None:
    iterations = np.arange(baseline_objective.shape[0])
    epsilon = np.finfo(np.float64).tiny
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    comparisons = (
        (
            axes[0],
            baseline_objective,
            learned_objective,
            "Condensed MPC objective",
        ),
        (
            axes[1],
            baseline_residual,
            learned_residual,
            "Projected-gradient residual",
        ),
    )
    for axis, baseline, learned, ylabel in comparisons:
        for values, label, color in (
            (baseline, "PGD", "#1f77b4"),
            (learned, "Augmented PGD", "#2ca02c"),
        ):
            mean = np.maximum(values.mean(axis=1), epsilon)
            lower = np.maximum(np.quantile(values, 0.1, axis=1), epsilon)
            upper = np.maximum(np.quantile(values, 0.9, axis=1), epsilon)
            axis.semilogy(
                iterations, mean, color=color, linewidth=2, label=label
            )
            axis.fill_between(
                iterations, lower, upper, color=color, alpha=0.18
            )
        axis.set_xlabel("Optimization iteration")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
    figure.suptitle("Unseen open-loop MPC tasks")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _problem_from_payload(task: dict, dtype: torch.dtype) -> LinearMPCProblem:
    dynamics = task.get("dynamics", ((1.0, 1.0), (0.0, 1.0)))
    input_matrix = task.get("input_matrix", ((0.0,), (1.0,)))
    state_cost = task.get("state_cost_diagonal", (1.0, 1.0))
    input_cost = task.get("input_cost_diagonal", (1.0,))
    terminal_cost = task.get("terminal_cost_diagonal", (1.0, 1.0))
    return LinearMPCProblem(
        dynamics=torch.tensor(dynamics, dtype=dtype),
        input_matrix=torch.tensor(input_matrix, dtype=dtype),
        state_cost=torch.diag(torch.tensor(state_cost, dtype=dtype)),
        input_cost=torch.diag(torch.tensor(input_cost, dtype=dtype)),
        terminal_cost=torch.diag(torch.tensor(terminal_cost, dtype=dtype)),
        horizon=int(task["prediction_horizon"]),
        input_lower_bound=-float(task["input_bound"]),
        input_upper_bound=float(task["input_bound"]),
    )


def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    model_config = config["model"]
    training = config["training"]
    seeds = config["seeds"]
    horizon = args.horizon or int(task["optimizer_horizon"])
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    output_dir = args.output_dir or args.checkpoint.parent / "open_loop_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(
        int(seeds["model"]),
        deterministic_algorithms=bool(training["deterministic_algorithms"]),
    )
    dtype = torch.float64 if training["dtype"] == "float64" else torch.float32
    problem = _problem_from_payload(task, dtype)
    test_loader = build_loader(
        problem=problem,
        size=int(task["test_size"]),
        initial_state_std=tuple(task["initial_state_std"]),
        task_seed=int(seeds["test_tasks"]),
        batch_size=int(task["test_size"]),
        shuffle=False,
    )
    test_batch = next(iter(test_loader))

    dimension = problem.control_dimension
    model = RecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=int(model_config["hidden_size"]),
        output_size=dimension,
        polynomial_degree=int(model_config["polynomial_degree"]),
        gamma=float(model_config["gamma"]),
        initial_coefficients=tuple(model_config["initial_coefficients"]),
        learn_initial_state=bool(model_config["learn_initial_state"]),
    ).to(dtype=dtype)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    with torch.no_grad():
        baseline = rollout_augmented_pgd(test_batch, horizon=horizon)
        learned = rollout_augmented_pgd(
            test_batch,
            horizon=horizon,
            model=model,
            normalize_features=bool(model_config["normalize_features"]),
        )

    arrays = {
        "baseline_objective": baseline.objective_history.cpu().numpy(),
        "learned_objective": learned.objective_history.cpu().numpy(),
        "baseline_projected_gradient_residual": (
            baseline.projected_gradient_residual_history.cpu().numpy()
        ),
        "learned_projected_gradient_residual": (
            learned.projected_gradient_residual_history.cpu().numpy()
        ),
        "baseline_maximum_violation": (
            baseline.maximum_violation_history.cpu().numpy()
        ),
        "learned_maximum_violation": (
            learned.maximum_violation_history.cpu().numpy()
        ),
    }
    summary = summarize_open_loop(
        arrays["baseline_objective"],
        arrays["learned_objective"],
        arrays["baseline_projected_gradient_residual"],
        arrays["learned_projected_gradient_residual"],
        arrays["baseline_maximum_violation"],
        arrays["learned_maximum_violation"],
    )
    trajectories_path = output_dir / "open_loop_trajectories.npz"
    np.savez_compressed(trajectories_path, **arrays)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_path = output_dir / "open_loop_comparison.png"
    plot_open_loop(
        arrays["baseline_objective"],
        arrays["learned_objective"],
        arrays["baseline_projected_gradient_residual"],
        arrays["learned_projected_gradient_residual"],
        plot_path,
    )

    print(f"Unseen test tasks: {summary['number_of_tasks']}")
    print(f"Rollout horizon:   {summary['horizon']}")
    print(
        "Average trajectory objective:\n"
        f"  PGD:           {summary['baseline_meta_loss']:.8f}\n"
        f"  Augmented PGD: {summary['learned_meta_loss']:.8f}\n"
        f"  Relative change: "
        f"{summary['relative_meta_loss_change_percent']:+.2f}%"
    )
    print(
        "Terminal projected-gradient residual:\n"
        f"  PGD:           "
        f"{summary['baseline_terminal_mean_projected_gradient_residual']:.8e}\n"
        f"  Augmented PGD: "
        f"{summary['learned_terminal_mean_projected_gradient_residual']:.8e}"
    )
    print(
        "Maximum constraint violation:\n"
        f"  PGD:           {summary['baseline_maximum_constraint_violation']:.2e}\n"
        f"  Augmented PGD: {summary['learned_maximum_constraint_violation']:.2e}"
    )
    print(f"\nPlot:         {plot_path}")
    print(f"Raw values:   {trajectories_path}")
    print(f"Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()

"""Paired-disturbance closed-loop comparison of PGD and augmented PGD."""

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

from experiments.mpc.evaluate_open_loop import _problem_from_payload
from l2o.evaluation import simulate_mpc_closed_loop
from l2o.models import RecurrentAugmentation
from l2o.reproducibility import make_generator, seed_everything
from l2o.tasks import generate_mpc_batch
from l2o.training import load_checkpoint


def parse_budgets(value: str) -> tuple[int, ...]:
    try:
        budgets = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Budgets must be comma-separated integers.") from error
    if not budgets or any(budget < 0 for budget in budgets):
        raise argparse.ArgumentTypeError("Budgets must be nonnegative.")
    if len(set(budgets)) != len(budgets):
        raise argparse.ArgumentTypeError("Budgets must be unique.")
    return tuple(sorted(budgets))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to CHECKPOINT_PARENT/closed_loop_evaluation.",
    )
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 1, 2, 3, 5, 10, 15),
    )
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--control-horizon", type=int, default=None)
    parser.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shift each method's previous plan (default: enabled).",
    )
    return parser.parse_args()


def summarize_closed_loop(
    budgets: np.ndarray,
    pgd_cost: np.ndarray,
    learned_cost: np.ndarray,
    pgd_residual: np.ndarray,
    learned_residual: np.ndarray,
    pgd_violation: np.ndarray,
    learned_violation: np.ndarray,
) -> dict:
    rows = []
    for index, budget in enumerate(budgets):
        pgd_mean = float(pgd_cost[index].mean())
        learned_mean = float(learned_cost[index].mean())
        rows.append(
            {
                "optimization_budget": int(budget),
                "pgd_mean_closed_loop_cost": pgd_mean,
                "learned_mean_closed_loop_cost": learned_mean,
                "relative_cost_change_percent": (
                    0.0
                    if pgd_mean == 0
                    else 100.0 * (learned_mean / pgd_mean - 1.0)
                ),
                "pgd_median_closed_loop_cost": float(
                    np.median(pgd_cost[index])
                ),
                "learned_median_closed_loop_cost": float(
                    np.median(learned_cost[index])
                ),
                "pgd_mean_solver_residual": float(
                    pgd_residual[index].mean()
                ),
                "learned_mean_solver_residual": float(
                    learned_residual[index].mean()
                ),
                "pgd_maximum_input_violation": float(
                    pgd_violation[index].max()
                ),
                "learned_maximum_input_violation": float(
                    learned_violation[index].max()
                ),
            }
        )
    return {
        "number_of_trials": int(pgd_cost.shape[1]),
        "paired_disturbances": True,
        "results_by_budget": rows,
    }


def plot_closed_loop(
    budgets: np.ndarray,
    pgd_cost: np.ndarray,
    learned_cost: np.ndarray,
    pgd_residual: np.ndarray,
    learned_residual: np.ndarray,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for values, label, color in (
        (pgd_cost, "PGD", "#1f77b4"),
        (learned_cost, "Augmented PGD", "#2ca02c"),
    ):
        mean = values.mean(axis=1)
        lower = np.quantile(values, 0.1, axis=1)
        upper = np.quantile(values, 0.9, axis=1)
        axes[0].semilogy(
            budgets,
            np.maximum(mean, np.finfo(np.float64).tiny),
            marker="o",
            color=color,
            label=label,
        )
        axes[0].fill_between(budgets, lower, upper, color=color, alpha=0.18)
    axes[0].set_xlabel("Optimization iterations per MPC step")
    axes[0].set_ylabel("Closed-loop control cost")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    epsilon = np.finfo(np.float64).tiny
    for values, label, color in (
        (pgd_residual, "PGD", "#1f77b4"),
        (learned_residual, "Augmented PGD", "#2ca02c"),
    ):
        mean = np.maximum(values.mean(axis=(1, 2)), epsilon)
        axes[1].semilogy(
            budgets, mean, marker="o", color=color, label=label
        )
    axes[1].set_xlabel("Optimization iterations per MPC step")
    axes[1].set_ylabel("Mean projected-gradient residual")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend()
    figure.suptitle("Paired-disturbance closed-loop MPC")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    model_config = config["model"]
    training = config["training"]
    seeds = config["seeds"]
    trials = args.trials or int(task["test_size"])
    control_horizon = args.control_horizon or int(task["control_horizon"])
    if trials <= 0 or control_horizon <= 0:
        raise ValueError("trials and control_horizon must be positive.")
    output_dir = args.output_dir or args.checkpoint.parent / "closed_loop_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(
        int(seeds["model"]),
        deterministic_algorithms=bool(training["deterministic_algorithms"]),
    )
    dtype = torch.float64 if training["dtype"] == "float64" else torch.float32
    problem = _problem_from_payload(task, dtype)
    initial_batch = generate_mpc_batch(
        problem,
        batch_size=trials,
        initial_state_std=tuple(task["initial_state_std"]),
        generator=make_generator(int(seeds["test_tasks"])),
    )
    disturbances = float(task["process_noise_std"]) * torch.randn(
        trials,
        control_horizon,
        problem.state_dimension,
        1,
        dtype=dtype,
        generator=make_generator(int(seeds["process_noise"])),
    )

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

    collected = {
        "pgd_cost": [],
        "learned_cost": [],
        "pgd_state": [],
        "learned_state": [],
        "pgd_control": [],
        "learned_control": [],
        "pgd_residual": [],
        "learned_residual": [],
        "pgd_initial_control": [],
        "learned_initial_control": [],
        "pgd_violation": [],
        "learned_violation": [],
    }
    with torch.no_grad():
        for budget in args.budgets:
            pgd = simulate_mpc_closed_loop(
                problem,
                initial_state=initial_batch.initial_state,
                disturbances=disturbances,
                optimization_budget=budget,
                warm_start=args.warm_start,
            )
            learned = simulate_mpc_closed_loop(
                problem,
                initial_state=initial_batch.initial_state,
                disturbances=disturbances,
                optimization_budget=budget,
                model=model,
                normalize_features=bool(model_config["normalize_features"]),
                warm_start=args.warm_start,
            )
            for prefix, result in (("pgd", pgd), ("learned", learned)):
                collected[f"{prefix}_cost"].append(result.total_cost)
                collected[f"{prefix}_state"].append(result.state_history)
                collected[f"{prefix}_control"].append(result.control_history)
                collected[f"{prefix}_residual"].append(
                    result.solver_projected_gradient_residual_history
                )
                collected[f"{prefix}_initial_control"].append(
                    result.solver_initial_control_history
                )
                collected[f"{prefix}_violation"].append(
                    result.maximum_planned_input_violation
                )

    arrays = {
        name: torch.stack(values).cpu().numpy()
        for name, values in collected.items()
    }
    budgets = np.asarray(args.budgets, dtype=np.int64)
    summary = summarize_closed_loop(
        budgets,
        arrays["pgd_cost"],
        arrays["learned_cost"],
        arrays["pgd_residual"],
        arrays["learned_residual"],
        arrays["pgd_violation"],
        arrays["learned_violation"],
    )
    summary["control_horizon"] = control_horizon
    summary["process_noise_std"] = float(task["process_noise_std"])
    summary["warm_start"] = bool(args.warm_start)

    raw_path = output_dir / "closed_loop_trajectories.npz"
    np.savez_compressed(
        raw_path,
        budgets=budgets,
        initial_state=initial_batch.initial_state.cpu().numpy(),
        disturbances=disturbances.cpu().numpy(),
        **arrays,
    )
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_path = output_dir / "closed_loop_comparison.png"
    plot_closed_loop(
        budgets,
        arrays["pgd_cost"],
        arrays["learned_cost"],
        arrays["pgd_residual"],
        arrays["learned_residual"],
        plot_path,
    )

    print(
        "Budget | PGD mean cost | Learned mean cost | Relative change | "
        "Max violations"
    )
    print(
        "-------+---------------+-------------------+-----------------+---------------"
    )
    for row in summary["results_by_budget"]:
        print(
            f"{row['optimization_budget']:6d} | "
            f"{row['pgd_mean_closed_loop_cost']:13.6f} | "
            f"{row['learned_mean_closed_loop_cost']:17.6f} | "
            f"{row['relative_cost_change_percent']:+14.2f}% | "
            f"{max(row['pgd_maximum_input_violation'], row['learned_maximum_input_violation']):.1e}"
        )
    print(f"\nPlot:         {plot_path}")
    print(f"Raw values:   {raw_path}")
    print(f"Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()

"""Validate the quadcopter MPC QP with PGD, FISTA, and high-accuracy OSQP."""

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
from matplotlib.lines import Line2D
import numpy as np
import torch

from l2o.baselines import solve_mpc_batch_with_osqp
from l2o.rollouts import rollout_augmented_pgd, rollout_fista
from l2o.tasks import build_quadcopter_mpc_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mpc_quadcopter/baseline_validation"),
    )
    parser.add_argument("--prediction-horizon", type=int, default=10)
    parser.add_argument(
        "--iterations",
        "--pgd-iterations",
        dest="iterations",
        type=int,
        default=5_000,
        help="Common iteration budget for PGD and FISTA.",
    )
    return parser.parse_args()


def plot_solver_comparison(
    *,
    pgd_objective: np.ndarray,
    pgd_residual: np.ndarray,
    fista_objective: np.ndarray,
    fista_residual: np.ndarray,
    osqp_objective: float,
    pgd_states: np.ndarray,
    fista_states: np.ndarray,
    osqp_states: np.ndarray,
    reference_state: np.ndarray,
    fista_absolute_inputs: np.ndarray,
    osqp_absolute_inputs: np.ndarray,
    input_lower_bound: np.ndarray,
    input_upper_bound: np.ndarray,
    path: Path,
) -> None:
    """Plot optimization convergence and the two predicted MPC trajectories."""

    iterations = np.arange(pgd_objective.size)
    epsilon = np.finfo(np.float64).eps
    pgd_objective_gap = np.maximum(pgd_objective - osqp_objective, epsilon)
    fista_objective_gap = np.maximum(fista_objective - osqp_objective, epsilon)
    pgd_residual = np.maximum(pgd_residual, epsilon)
    fista_residual = np.maximum(fista_residual, epsilon)
    prediction_steps = np.arange(pgd_states.shape[0])
    control_steps = np.arange(fista_absolute_inputs.shape[0])

    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    axes[0, 0].semilogy(
        iterations,
        pgd_objective_gap,
        color="#1f77b4",
        linewidth=2,
        label="PGD",
    )
    axes[0, 0].semilogy(
        iterations,
        fista_objective_gap,
        color="#2ca02c",
        linewidth=2,
        label="FISTA",
    )
    axes[0, 0].set_xlabel("Optimization iteration")
    axes[0, 0].set_ylabel("Objective gap to OSQP")
    axes[0, 0].grid(True, which="both", alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].semilogy(
        iterations,
        pgd_residual,
        color="#1f77b4",
        linewidth=2,
        label="PGD",
    )
    axes[0, 1].semilogy(
        iterations,
        fista_residual,
        color="#2ca02c",
        linewidth=2,
        label="FISTA",
    )
    axes[0, 1].set_xlabel("Optimization iteration")
    axes[0, 1].set_ylabel("Projected-gradient residual")
    axes[0, 1].grid(True, which="both", alpha=0.25)
    axes[0, 1].legend()

    yaw_index = 2
    axes[1, 0].plot(
        prediction_steps,
        pgd_states[:, yaw_index],
        marker="o",
        label="PGD",
        color="#1f77b4",
    )
    axes[1, 0].plot(
        prediction_steps,
        fista_states[:, yaw_index],
        marker="s",
        label="FISTA",
        color="#2ca02c",
    )
    axes[1, 0].plot(
        prediction_steps,
        osqp_states[:, yaw_index],
        linestyle="--",
        marker="x",
        label="OSQP",
        color="#ff7f0e",
    )
    axes[1, 0].axhline(
        reference_state[yaw_index],
        color="black",
        linestyle=":",
        label="reference",
    )
    axes[1, 0].set_xlabel("Prediction step")
    axes[1, 0].set_ylabel(r"Yaw $\psi$ [rad]")
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend()

    colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
    for input_index, color in enumerate(colors):
        axes[1, 1].step(
            control_steps,
            fista_absolute_inputs[:, input_index],
            where="post",
            color=color,
        )
        axes[1, 1].step(
            control_steps,
            osqp_absolute_inputs[:, input_index],
            where="post",
            color=color,
            linestyle="--",
            alpha=0.8,
        )
    axes[1, 1].axhline(
        input_lower_bound.min(), color="black", linestyle=":", linewidth=1
    )
    axes[1, 1].axhline(
        input_upper_bound.max(), color="black", linestyle=":", linewidth=1
    )
    axes[1, 1].set_xlabel("Prediction step")
    axes[1, 1].set_ylabel("Absolute rotor thrust")
    axes[1, 1].grid(True, alpha=0.25)
    method_handles = [
        Line2D([0], [0], color="black", linestyle="-", label="FISTA"),
        Line2D([0], [0], color="black", linestyle="--", label="OSQP"),
    ]
    rotor_handles = [
        Line2D([0], [0], color=color, label=f"rotor {index + 1}")
        for index, color in enumerate(colors)
    ]
    axes[1, 1].legend(
        handles=method_handles + rotor_handles,
        ncol=3,
        fontsize=8,
    )

    figure.suptitle(
        "12-state quadcopter MPC: PGD and FISTA validation against OSQP"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_comparison(
    *,
    output_dir: Path,
    prediction_horizon: int,
    iterations: int,
) -> dict:
    if prediction_horizon <= 0:
        raise ValueError("prediction_horizon must be positive.")
    if iterations <= 0:
        raise ValueError("iterations must be positive.")
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark = build_quadcopter_mpc_benchmark(
        horizon=prediction_horizon,
        dtype=torch.float64,
    )
    batch = benchmark.batch
    with torch.no_grad():
        pgd = rollout_augmented_pgd(batch, horizon=iterations)
        fista = rollout_fista(batch, horizon=iterations)
        osqp_result = solve_mpc_batch_with_osqp(batch)

    pgd_control = pgd.final_control
    fista_control = fista.final_control
    osqp_control = osqp_result.control
    pgd_states = batch.predicted_states(pgd_control)
    fista_states = batch.predicted_states(fista_control)
    osqp_states = batch.predicted_states(osqp_control)
    pgd_objective = pgd.objective_history[:, 0].cpu().numpy()
    pgd_residual = (
        pgd.projected_gradient_residual_history[:, 0].cpu().numpy()
    )
    fista_objective = fista.objective_history[:, 0].cpu().numpy()
    fista_residual = (
        fista.projected_gradient_residual_history[:, 0].cpu().numpy()
    )
    osqp_objective = float(osqp_result.objective[0])
    initial_gap = float(pgd_objective[0] - osqp_objective)
    pgd_terminal_gap = float(pgd_objective[-1] - osqp_objective)
    fista_terminal_gap = float(fista_objective[-1] - osqp_objective)
    pgd_relative_terminal_gap = (
        pgd_terminal_gap / initial_gap if initial_gap > 0 else float("nan")
    )
    fista_relative_terminal_gap = (
        fista_terminal_gap / initial_gap if initial_gap > 0 else float("nan")
    )

    input_dimension = benchmark.problem.input_dimension
    pgd_input_deviation = (
        pgd_control[0].reshape(prediction_horizon, input_dimension).cpu().numpy()
    )
    fista_input_deviation = (
        fista_control[0]
        .reshape(prediction_horizon, input_dimension)
        .cpu()
        .numpy()
    )
    osqp_input_deviation = (
        osqp_control[0]
        .reshape(prediction_horizon, input_dimension)
        .cpu()
        .numpy()
    )
    hover = float(benchmark.hover_input.item())
    arrays = {
        "pgd_objective": pgd_objective,
        "pgd_projected_gradient_residual": pgd_residual,
        "fista_objective": fista_objective,
        "fista_projected_gradient_residual": fista_residual,
        "pgd_control_deviation": pgd_input_deviation,
        "fista_control_deviation": fista_input_deviation,
        "osqp_control_deviation": osqp_input_deviation,
        "pgd_predicted_states": pgd_states[0, :, :, 0].cpu().numpy(),
        "fista_predicted_states": fista_states[0, :, :, 0].cpu().numpy(),
        "osqp_predicted_states": osqp_states[0, :, :, 0].cpu().numpy(),
        "reference_state": batch.effective_reference_state[0, :, 0].cpu().numpy(),
    }
    summary = {
        "state_dimension": benchmark.problem.state_dimension,
        "input_dimension": input_dimension,
        "prediction_horizon": prediction_horizon,
        "condensed_control_dimension": benchmark.problem.control_dimension,
        "iterations": iterations,
        "smoothness": float(benchmark.problem.smoothness),
        "strong_convexity": float(benchmark.problem.strong_convexity),
        "hessian_condition_number": float(
            benchmark.problem.smoothness / benchmark.problem.strong_convexity
        ),
        "pgd_initial_objective": float(pgd_objective[0]),
        "pgd_terminal_objective": float(pgd_objective[-1]),
        "osqp_objective": osqp_objective,
        "pgd_terminal_objective_gap": pgd_terminal_gap,
        "pgd_fraction_of_initial_gap_remaining": pgd_relative_terminal_gap,
        "pgd_terminal_projected_gradient_residual": float(pgd_residual[-1]),
        "pgd_maximum_constraint_violation": float(
            pgd.maximum_violation_history.max()
        ),
        "fista_terminal_objective": float(fista_objective[-1]),
        "fista_terminal_objective_gap": fista_terminal_gap,
        "fista_fraction_of_initial_gap_remaining": fista_relative_terminal_gap,
        "fista_terminal_projected_gradient_residual": float(fista_residual[-1]),
        "fista_maximum_constraint_violation": float(
            fista.maximum_violation_history.max()
        ),
        "osqp_projected_gradient_residual": float(
            osqp_result.projected_gradient_residual[0]
        ),
        "osqp_iterations": osqp_result.iterations[0],
        "osqp_status": osqp_result.statuses[0],
        "osqp_setup_time_seconds": osqp_result.setup_time_seconds,
        "osqp_solve_time_seconds": osqp_result.solve_time_seconds[0],
        "uses_state_constraints": False,
    }

    raw_path = output_dir / "solver_comparison.npz"
    np.savez_compressed(raw_path, **arrays)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_path = output_dir / "pgd_fista_vs_osqp.png"
    plot_solver_comparison(
        pgd_objective=arrays["pgd_objective"],
        pgd_residual=arrays["pgd_projected_gradient_residual"],
        fista_objective=arrays["fista_objective"],
        fista_residual=arrays["fista_projected_gradient_residual"],
        osqp_objective=osqp_objective,
        pgd_states=arrays["pgd_predicted_states"],
        fista_states=arrays["fista_predicted_states"],
        osqp_states=arrays["osqp_predicted_states"],
        reference_state=arrays["reference_state"],
        fista_absolute_inputs=arrays["fista_control_deviation"] + hover,
        osqp_absolute_inputs=arrays["osqp_control_deviation"] + hover,
        input_lower_bound=benchmark.absolute_input_lower_bound.cpu().numpy(),
        input_upper_bound=benchmark.absolute_input_upper_bound.cpu().numpy(),
        path=plot_path,
    )
    summary["plot_path"] = str(plot_path)
    summary["raw_path"] = str(raw_path)
    summary["summary_path"] = str(summary_path)
    return summary


def main() -> None:
    args = parse_args()
    summary = run_comparison(
        output_dir=args.output_dir,
        prediction_horizon=args.prediction_horizon,
        iterations=args.iterations,
    )
    print(
        "Quadcopter MPC QP\n"
        f"  states / inputs:       {summary['state_dimension']} / "
        f"{summary['input_dimension']}\n"
        f"  prediction horizon:    {summary['prediction_horizon']}\n"
        f"  condensed dimension:   {summary['condensed_control_dimension']}\n"
        f"  Hessian condition:     {summary['hessian_condition_number']:.3e}"
    )
    print(
        "\nSolution check\n"
        f"  OSQP status:           {summary['osqp_status']}\n"
        f"  OSQP objective:        {summary['osqp_objective']:.10f}\n"
        f"  PGD objective:         {summary['pgd_terminal_objective']:.10f}\n"
        f"  PGD objective gap:     {summary['pgd_terminal_objective_gap']:.3e}\n"
        f"  PGD residual:          "
        f"{summary['pgd_terminal_projected_gradient_residual']:.3e}\n"
        f"  FISTA objective:       {summary['fista_terminal_objective']:.10f}\n"
        f"  FISTA objective gap:   {summary['fista_terminal_objective_gap']:.3e}\n"
        f"  FISTA residual:        "
        f"{summary['fista_terminal_projected_gradient_residual']:.3e}\n"
        f"  OSQP residual:         "
        f"{summary['osqp_projected_gradient_residual']:.3e}\n"
        f"  maximum violation:     "
        f"{max(summary['pgd_maximum_constraint_violation'], summary['fista_maximum_constraint_violation']):.3e}"
    )
    print(
        f"\nPlot:         {summary['plot_path']}\n"
        f"Raw values:   {summary['raw_path']}\n"
        f"Summary JSON: {summary['summary_path']}"
    )


if __name__ == "__main__":
    main()

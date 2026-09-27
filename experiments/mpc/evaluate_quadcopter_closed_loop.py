"""Evaluate fixed-budget optimizers on paired quadcopter tracking trials."""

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

from l2o.evaluation import ClosedLoopMPCResult, simulate_mpc_closed_loop
from l2o.models import OptimizerFeatureScales, RecurrentAugmentation
from l2o.reproducibility import make_generator, seed_everything
from l2o.tasks import (
    LinearMPCProblem,
    QuadcopterTrajectoryDistribution,
    build_quadcopter_mpc_benchmark,
    generate_quadcopter_mpc_batch,
    generate_quadcopter_reference_trajectories,
)
from l2o.training import load_checkpoint


DEFAULT_CHECKPOINT = Path(
    "outputs/mpc_quadcopter/cold_start_medium/seed_82001/best.pt"
)


def parse_budgets(value: str) -> tuple[int, ...]:
    try:
        budgets = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Budgets must be comma-separated integers."
        ) from error
    if not budgets or any(budget < 0 for budget in budgets):
        raise argparse.ArgumentTypeError("Budgets must be nonnegative.")
    if len(set(budgets)) != len(budgets):
        raise argparse.ArgumentTypeError("Budgets must be unique.")
    return tuple(sorted(budgets))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--budgets", type=parse_budgets, default=(5, 10, 20))
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--control-horizon", type=int, default=30)
    parser.add_argument("--trajectory-seed", type=int, default=76_201)
    parser.add_argument("--waypoints", type=int, default=4)
    parser.add_argument("--position-half-width", type=float, default=0.25)
    parser.add_argument("--vertical-half-width", type=float, default=0.20)
    parser.add_argument("--yaw-half-width", type=float, default=0.15)
    parser.add_argument(
        "--disturbance-scale",
        type=float,
        default=1.0,
        help="Multiplier for the declared state-specific disturbance standard deviations.",
    )
    parser.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Shift each first-order method's previous plan (default: cold start).",
    )
    return parser.parse_args()


def _build_model(checkpoint: dict, control_dimension: int) -> RecurrentAugmentation:
    config = checkpoint["experiment_config"]
    model_config = config["model"]
    dtype = (
        torch.float64
        if config["training"]["dtype"] == "float64"
        else torch.float32
    )
    return RecurrentAugmentation(
        input_size=2 * control_dimension + 1,
        hidden_size=int(model_config["hidden_size"]),
        output_size=control_dimension,
        polynomial_degree=int(model_config["polynomial_degree"]),
        gamma=float(model_config["gamma"]),
        initial_coefficients=tuple(model_config["initial_coefficients"]),
        learn_initial_state=bool(model_config["learn_initial_state"]),
    ).to(dtype=dtype)


def _tracking_metrics(result: ClosedLoopMPCResult) -> dict[str, torch.Tensor]:
    error = result.state_history - result.reference_history
    return {
        "position_rmse": torch.sqrt(
            error[:, :, 3:6].square().mean(dim=(0, 2, 3))
        ),
        "yaw_rmse": torch.sqrt(
            error[:, :, 2].square().mean(dim=(0, 2))
        ),
        "mean_solver_residual": (
            result.solver_projected_gradient_residual_history.mean(dim=0)
        ),
    }


def summarize_results(
    *,
    budgets: np.ndarray,
    arrays: dict[str, np.ndarray],
    osqp_arrays: dict[str, np.ndarray],
) -> dict:
    rows = []
    osqp_mean_cost = float(osqp_arrays["cost"].mean())
    for budget_index, budget in enumerate(budgets):
        row: dict[str, float | int] = {"optimization_budget": int(budget)}
        for method in ("pgd", "fista", "learned"):
            cost = arrays[f"{method}_cost"][budget_index]
            mean_cost = float(cost.mean())
            row[f"{method}_mean_closed_loop_cost"] = mean_cost
            row[f"{method}_median_closed_loop_cost"] = float(np.median(cost))
            row[f"{method}_mean_position_rmse"] = float(
                arrays[f"{method}_position_rmse"][budget_index].mean()
            )
            row[f"{method}_mean_yaw_rmse"] = float(
                arrays[f"{method}_yaw_rmse"][budget_index].mean()
            )
            row[f"{method}_mean_solver_residual"] = float(
                arrays[f"{method}_residual"][budget_index].mean()
            )
            row[f"{method}_maximum_input_violation"] = float(
                arrays[f"{method}_violation"][budget_index].max()
            )
            row[f"{method}_cost_over_osqp"] = (
                mean_cost / osqp_mean_cost if osqp_mean_cost > 0 else 1.0
            )
        rows.append(row)
    return {
        "number_of_trials": int(arrays["pgd_cost"].shape[1]),
        "paired_initial_states_references_and_disturbances": True,
        "osqp_mean_closed_loop_cost": osqp_mean_cost,
        "osqp_mean_position_rmse": float(
            osqp_arrays["position_rmse"].mean()
        ),
        "osqp_mean_yaw_rmse": float(osqp_arrays["yaw_rmse"].mean()),
        "osqp_maximum_input_violation": float(
            osqp_arrays["violation"].max()
        ),
        "results_by_budget": rows,
    }


def plot_budget_comparison(
    *,
    budgets: np.ndarray,
    arrays: dict[str, np.ndarray],
    osqp_arrays: dict[str, np.ndarray],
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    methods = (
        ("pgd", "PGD", "#1f77b4"),
        ("fista", "FISTA", "#ff7f0e"),
        ("learned", "Learned PGD", "#2ca02c"),
    )
    for key, label, color in methods:
        for axis, metric in zip(
            axes,
            ("cost", "position_rmse", "residual"),
            strict=True,
        ):
            values = arrays[f"{key}_{metric}"]
            mean = values.mean(axis=1)
            axis.semilogy(
                budgets,
                np.maximum(mean, np.finfo(np.float64).tiny),
                marker="o",
                color=color,
                label=label,
            )
    axes[0].axhline(
        osqp_arrays["cost"].mean(),
        color="black",
        linestyle="--",
        label="Converged OSQP",
    )
    axes[1].axhline(
        osqp_arrays["position_rmse"].mean(),
        color="black",
        linestyle="--",
        label="Converged OSQP",
    )
    axes[0].set_ylabel("Closed-loop cost")
    axes[1].set_ylabel("Position RMSE")
    axes[2].set_ylabel("Mean projected-gradient residual")
    for axis in axes:
        axis.set_xlabel("Iterations per MPC step")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
    figure.suptitle("Paired time-varying quadcopter tracking")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_representative_trajectory(
    *,
    arrays: dict[str, np.ndarray],
    osqp_arrays: dict[str, np.ndarray],
    maximum_budget_index: int,
    path: Path,
) -> None:
    state_indices = (3, 4, 5, 2)
    labels = ("x position", "y position", "z position", "yaw")
    reference = osqp_arrays["reference"][:, 0, :, 0]
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), sharex=True)
    for axis, state_index, label in zip(
        axes.flat, state_indices, labels, strict=True
    ):
        axis.plot(
            reference[:, state_index],
            color="black",
            linestyle="--",
            linewidth=2.0,
            label="Reference",
        )
        for key, method_label, color in (
            ("pgd", "PGD", "#1f77b4"),
            ("fista", "FISTA", "#ff7f0e"),
            ("learned", "Learned PGD", "#2ca02c"),
        ):
            axis.plot(
                arrays[f"{key}_state"][
                    maximum_budget_index, :, 0, state_index, 0
                ],
                color=color,
                label=method_label,
            )
        axis.plot(
            osqp_arrays["state"][:, 0, state_index, 0],
            color="#9467bd",
            label="Converged OSQP",
        )
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel("Control step")
    axes[1, 1].set_xlabel("Control step")
    axes[0, 0].legend(ncol=2)
    figure.suptitle("Representative trial at the largest iteration budget")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _collect_result(result: ClosedLoopMPCResult) -> dict[str, torch.Tensor]:
    metrics = _tracking_metrics(result)
    return {
        "cost": result.total_cost,
        "state": result.state_history,
        "control": result.control_history,
        "reference": result.reference_history,
        "stage_cost": result.stage_cost_history,
        "residual": metrics["mean_solver_residual"],
        "position_rmse": metrics["position_rmse"],
        "yaw_rmse": metrics["yaw_rmse"],
        "violation": result.maximum_planned_input_violation,
    }


def evaluate_paired_controllers(
    *,
    problem: LinearMPCProblem,
    initial_state: torch.Tensor,
    disturbances: torch.Tensor,
    reference_trajectory: torch.Tensor,
    model: RecurrentAugmentation,
    budgets: tuple[int, ...],
    normalize_features: bool,
    warm_start: bool,
    feature_scales: OptimizerFeatureScales | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run all controllers on exactly paired closed-loop trials."""

    collected: dict[str, list[torch.Tensor]] = {
        f"{method}_{metric}": []
        for method in ("pgd", "fista", "learned")
        for metric in (
            "cost",
            "state",
            "control",
            "reference",
            "stage_cost",
            "residual",
            "position_rmse",
            "yaw_rmse",
            "violation",
        )
    }
    with torch.no_grad():
        osqp = simulate_mpc_closed_loop(
            problem,
            initial_state=initial_state,
            disturbances=disturbances,
            optimization_budget=None,
            reference_trajectory=reference_trajectory,
            solver="osqp",
        )
        for budget in budgets:
            results = {
                "pgd": simulate_mpc_closed_loop(
                    problem,
                    initial_state=initial_state,
                    disturbances=disturbances,
                    optimization_budget=budget,
                    reference_trajectory=reference_trajectory,
                    warm_start=warm_start,
                    solver="pgd",
                ),
                "fista": simulate_mpc_closed_loop(
                    problem,
                    initial_state=initial_state,
                    disturbances=disturbances,
                    optimization_budget=budget,
                    reference_trajectory=reference_trajectory,
                    warm_start=warm_start,
                    solver="fista",
                ),
                "learned": simulate_mpc_closed_loop(
                    problem,
                    initial_state=initial_state,
                    disturbances=disturbances,
                    optimization_budget=budget,
                    reference_trajectory=reference_trajectory,
                    model=model,
                    normalize_features=normalize_features,
                    feature_scales=feature_scales,
                    warm_start=warm_start,
                    solver="pgd",
                ),
            }
            for method, result in results.items():
                for metric, value in _collect_result(result).items():
                    collected[f"{method}_{metric}"].append(value)

    arrays = {
        name: torch.stack(values).cpu().numpy()
        for name, values in collected.items()
    }
    osqp_arrays = {
        name: value.cpu().numpy()
        for name, value in _collect_result(osqp).items()
    }
    return arrays, osqp_arrays


def run_evaluation(args: argparse.Namespace) -> tuple[Path, dict]:
    if args.trials <= 0 or args.control_horizon <= 0:
        raise ValueError("trials and control_horizon must be positive.")
    if args.disturbance_scale < 0:
        raise ValueError("disturbance_scale must be nonnegative.")

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    training = config["training"]
    seeds = config["seeds"]
    dtype = torch.float64 if training["dtype"] == "float64" else torch.float32
    seed_everything(
        int(seeds["model"]),
        deterministic_algorithms=bool(training["deterministic_algorithms"]),
    )
    benchmark = build_quadcopter_mpc_benchmark(
        horizon=int(task["prediction_horizon"]),
        dtype=dtype,
    )
    initial_batch = generate_quadcopter_mpc_batch(
        benchmark,
        batch_size=args.trials,
        spread=float(task["test_spread"]),
        generator=make_generator(int(seeds["test_tasks"])),
    )
    trajectory_distribution = QuadcopterTrajectoryDistribution(
        number_of_waypoints=args.waypoints,
        position_half_width=(
            args.position_half_width,
            args.position_half_width,
            args.vertical_half_width,
        ),
        yaw_half_width=args.yaw_half_width,
    )
    references = generate_quadcopter_reference_trajectories(
        benchmark.problem,
        initial_state=initial_batch.initial_state,
        number_of_steps=args.control_horizon + benchmark.problem.horizon,
        generator=make_generator(args.trajectory_seed),
        distribution=trajectory_distribution,
    )
    base_disturbance_std = torch.tensor(
        [
            0.002,
            0.002,
            0.002,
            0.002,
            0.002,
            0.002,
            0.005,
            0.005,
            0.005,
            0.005,
            0.005,
            0.005,
        ],
        dtype=dtype,
    )
    disturbances = (
        args.disturbance_scale
        * base_disturbance_std[None, None, :, None]
        * torch.randn(
            args.trials,
            args.control_horizon,
            benchmark.problem.state_dimension,
            1,
            dtype=dtype,
            generator=make_generator(int(seeds["process_noise"])),
        )
    )

    model = _build_model(checkpoint, benchmark.problem.control_dimension)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    normalize_features = bool(config["model"]["normalize_features"])

    arrays, osqp_arrays = evaluate_paired_controllers(
        problem=benchmark.problem,
        initial_state=initial_batch.initial_state,
        disturbances=disturbances,
        reference_trajectory=references,
        model=model,
        budgets=args.budgets,
        normalize_features=normalize_features,
        warm_start=args.warm_start,
    )
    budgets = np.asarray(args.budgets, dtype=np.int64)
    summary = summarize_results(
        budgets=budgets,
        arrays=arrays,
        osqp_arrays=osqp_arrays,
    )
    summary.update(
        {
            "control_horizon": args.control_horizon,
            "prediction_horizon": benchmark.problem.horizon,
            "warm_start": bool(args.warm_start),
            "trajectory_seed": args.trajectory_seed,
            "process_noise_seed": int(seeds["process_noise"]),
            "disturbance_scale": args.disturbance_scale,
            "trajectory_distribution": {
                "number_of_waypoints": args.waypoints,
                "horizontal_position_half_width": args.position_half_width,
                "vertical_position_half_width": args.vertical_half_width,
                "yaw_center": 1.0,
                "yaw_half_width": args.yaw_half_width,
            },
        }
    )

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.checkpoint.parent / "trajectory_closed_loop"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "closed_loop_trajectories.npz",
        budgets=budgets,
        initial_state=initial_batch.initial_state.cpu().numpy(),
        reference_trajectory=references.cpu().numpy(),
        disturbances=disturbances.cpu().numpy(),
        **arrays,
        **{f"osqp_{name}": value for name, value in osqp_arrays.items()},
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_budget_comparison(
        budgets=budgets,
        arrays=arrays,
        osqp_arrays=osqp_arrays,
        path=output_dir / "budget_comparison.png",
    )
    plot_representative_trajectory(
        arrays=arrays,
        osqp_arrays=osqp_arrays,
        maximum_budget_index=len(budgets) - 1,
        path=output_dir / "representative_trajectory.png",
    )
    return output_dir, summary


def main() -> None:
    args = parse_args()
    output_dir, summary = run_evaluation(args)
    print(
        "Budget | PGD cost | FISTA cost | Learned cost | OSQP cost | "
        "Learned/OSQP"
    )
    print("-------+----------+------------+--------------+-----------+-------------")
    for row in summary["results_by_budget"]:
        print(
            f"{row['optimization_budget']:6d} | "
            f"{row['pgd_mean_closed_loop_cost']:8.4f} | "
            f"{row['fista_mean_closed_loop_cost']:10.4f} | "
            f"{row['learned_mean_closed_loop_cost']:12.4f} | "
            f"{summary['osqp_mean_closed_loop_cost']:9.4f} | "
            f"{row['learned_cost_over_osqp']:11.4f}"
        )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

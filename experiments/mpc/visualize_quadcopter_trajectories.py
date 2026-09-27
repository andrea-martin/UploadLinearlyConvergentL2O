"""Visualize paired quadcopter spatial trajectories from saved diagnostics."""

from __future__ import annotations

import argparse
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

from experiments.mpc.evaluate_quadcopter_closed_loop import parse_budgets


DEFAULT_DIAGNOSTIC_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/"
    "validation_distribution_shift"
)
METHODS = (
    ("osqp", "OSQP", "black"),
    ("pgd", "PGD", "#1f77b4"),
    ("fista", "FISTA", "#ff7f0e"),
    ("learned", "Learned PGD", "#2ca02c"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic-dir", type=Path, default=DEFAULT_DIAGNOSTIC_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--budgets", type=parse_budgets, default=(5, 10, 20))
    parser.add_argument("--model-seed", type=int, default=86_001)
    parser.add_argument(
        "--challenge-quantile",
        type=float,
        default=0.90,
        help="Quantile used to choose a difficult baseline episode.",
    )
    parser.add_argument(
        "--challenge-budget",
        type=int,
        default=5,
        help="Budget used for the baseline difficulty score.",
    )
    return parser.parse_args()


def closest_quantile_index(values: np.ndarray, quantile: float) -> int:
    """Select the observation closest to a declared empirical quantile."""

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("values must be a nonempty finite vector.")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must lie in [0, 1].")
    target = np.quantile(values, quantile)
    return int(np.argmin(np.abs(values - target)))


def select_episodes(
    *,
    osqp_cost: np.ndarray,
    pgd_cost: np.ndarray,
    fista_cost: np.ndarray,
    challenge_quantile: float,
) -> dict[str, dict[str, float | int | str]]:
    """Select representative and difficult episodes without learned outcomes."""

    arrays = tuple(
        np.asarray(value, dtype=np.float64)
        for value in (osqp_cost, pgd_cost, fista_cost)
    )
    if any(value.ndim != 1 for value in arrays):
        raise ValueError("Cost arrays must be vectors.")
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("Cost arrays must have matching shapes.")
    if np.any(arrays[0] <= 0) or not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("Costs must be finite and OSQP costs must be positive.")
    representative = closest_quantile_index(arrays[0], 0.5)
    baseline_ratio = np.maximum(arrays[1] / arrays[0], arrays[2] / arrays[0])
    challenging = closest_quantile_index(baseline_ratio, challenge_quantile)
    return {
        "representative": {
            "episode_index": representative,
            "selection_rule": "OSQP cost closest to its empirical median",
            "selection_value": float(arrays[0][representative]),
        },
        "challenging": {
            "episode_index": challenging,
            "selection_rule": (
                "maximum PGD/FISTA cost ratio closest to the declared quantile"
            ),
            "selection_value": float(baseline_ratio[challenging]),
            "selection_quantile": challenge_quantile,
        },
    }


def _trace_key(method: str, *, budget: int, model_seed: int) -> str:
    if method == "osqp":
        return "osqp"
    if method == "learned":
        return f"learned_s{model_seed}_b{budget}"
    return f"{method}_b{budget}"


def _raw_array(
    raw: np.lib.npyio.NpzFile,
    trace: str,
    metric: str,
) -> np.ndarray:
    key = f"{trace}__{metric}"
    if key not in raw:
        raise ValueError(f"Raw diagnostic is missing '{key}'.")
    return np.asarray(raw[key])


def _equal_spatial_limits(
    trajectories: list[np.ndarray],
    targets: list[np.ndarray],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    points = np.concatenate((*trajectories, *[target[None] for target in targets]))
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    radius = 0.55 * float(np.max(maximum - minimum))
    radius = max(radius, 1e-3)
    return tuple((float(value - radius), float(value + radius)) for value in center)


def plot_spatial_trajectories(
    *,
    raw: np.lib.npyio.NpzFile,
    selections: dict[str, dict[str, Any]],
    budgets: tuple[int, ...],
    model_seed: int,
    path: Path,
) -> None:
    figure = plt.figure(figsize=(5.2 * len(budgets), 9.0))
    axes = np.empty((2, len(budgets)), dtype=object)
    trajectories: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for row, selection_name in enumerate(("representative", "challenging")):
        episode = int(selections[selection_name]["episode_index"])
        target = _raw_array(raw, "osqp", "reference")[episode, 0, 3:6, 0]
        targets.append(target)
        for column, budget in enumerate(budgets):
            axis = figure.add_subplot(
                2,
                len(budgets),
                row * len(budgets) + column + 1,
                projection="3d",
            )
            axes[row, column] = axis
            for method, label, color in METHODS:
                trace = _trace_key(method, budget=budget, model_seed=model_seed)
                position = _raw_array(raw, trace, "state")[episode, :, 3:6, 0]
                trajectories.append(position)
                axis.plot(
                    position[:, 0],
                    position[:, 1],
                    position[:, 2],
                    color=color,
                    linewidth=2.0,
                    marker="o",
                    markevery=max(1, len(position) // 6),
                    markersize=3,
                    label=label,
                )
            start = _raw_array(raw, "osqp", "state")[episode, 0, 3:6, 0]
            axis.scatter(*start, marker="D", s=45, color="#9467bd", label="Start")
            axis.scatter(*target, marker="*", s=130, color="#d62728", label="Target")
            title_prefix = (
                "Median-OSQP-cost episode"
                if row == 0
                else "90th-percentile baseline challenge"
            )
            axis.set_title(f"{title_prefix} {episode}; budget {budget}", fontsize=10)
            axis.set_xlabel("x position [m]")
            axis.set_ylabel("y position [m]")
            axis.set_zlabel("z position [m]")
            axis.grid(True, alpha=0.25)
            axis.view_init(elev=24, azim=-58)
    limits = _equal_spatial_limits(trajectories, targets)
    for axis in axes.flat:
        axis.set_xlim(*limits[0])
        axis.set_ylim(*limits[1])
        axis.set_zlim(*limits[2])
        axis.set_box_aspect((1, 1, 1))
    axes[0, 0].legend(fontsize=7, loc="upper left")
    figure.suptitle(
        f"Paired quadcopter spatial trajectories (learned model seed {model_seed})"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_tracking_details(
    *,
    raw: np.lib.npyio.NpzFile,
    selections: dict[str, dict[str, Any]],
    budgets: tuple[int, ...],
    model_seed: int,
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        4,
        len(budgets),
        figsize=(5.0 * len(budgets), 12.0),
        sharex=True,
    )
    for episode_block, selection_name in enumerate(("representative", "challenging")):
        episode = int(selections[selection_name]["episode_index"])
        for column, budget in enumerate(budgets):
            position_axis = axes[2 * episode_block, column]
            yaw_axis = axes[2 * episode_block + 1, column]
            for method, label, color in METHODS:
                trace = _trace_key(method, budget=budget, model_seed=model_seed)
                state = _raw_array(raw, trace, "state")[episode]
                reference = _raw_array(raw, trace, "reference")[episode]
                error = state - reference
                position_error = np.linalg.norm(error[:, 3:6, 0], axis=1)
                yaw_error = np.abs(error[:, 2, 0])
                time = np.arange(len(position_error))
                position_axis.semilogy(
                    time,
                    np.maximum(position_error, np.finfo(float).tiny),
                    color=color,
                    label=label,
                )
                yaw_axis.semilogy(
                    time,
                    np.maximum(yaw_error, np.finfo(float).tiny),
                    color=color,
                    label=label,
                )
            episode_label = "representative" if episode_block == 0 else "challenging"
            position_axis.set_title(f"{episode_label} episode {episode}, budget {budget}")
            position_axis.set_ylabel("Position-error norm [m]")
            yaw_axis.set_ylabel("Absolute yaw error [rad]")
            yaw_axis.set_xlabel("Control step")
            position_axis.grid(True, which="both", alpha=0.25)
            yaw_axis.grid(True, which="both", alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Tracking errors accompanying the 3D trajectories")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_visualization(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    if not 0.0 <= args.challenge_quantile <= 1.0:
        raise ValueError("challenge_quantile must lie in [0, 1].")
    if args.challenge_budget < 0:
        raise ValueError("challenge_budget must be nonnegative.")
    summary_path = args.diagnostic_dir / "summary.json"
    raw_path = args.diagnostic_dir / "raw_metrics.npz"
    with summary_path.open("r", encoding="utf-8") as stream:
        source_summary = json.load(stream)
    if args.model_seed not in source_summary["model_seeds"]:
        raise ValueError("model_seed is not present in the source diagnostic.")
    if args.challenge_budget not in source_summary["budgets"]:
        raise ValueError("challenge_budget is not present in the source diagnostic.")
    for budget in args.budgets:
        if budget not in source_summary["budgets"]:
            raise ValueError(f"Budget {budget} is not present in the source diagnostic.")
    with np.load(raw_path) as raw:
        osqp_cost = _raw_array(raw, "osqp", "total_closed_loop_cost")
        pgd_cost = _raw_array(
            raw, f"pgd_b{args.challenge_budget}", "total_closed_loop_cost"
        )
        fista_cost = _raw_array(
            raw, f"fista_b{args.challenge_budget}", "total_closed_loop_cost"
        )
        selections = select_episodes(
            osqp_cost=osqp_cost,
            pgd_cost=pgd_cost,
            fista_cost=fista_cost,
            challenge_quantile=args.challenge_quantile,
        )
        output_dir = args.output_dir or args.diagnostic_dir / "trajectory_visualization"
        output_dir.mkdir(parents=True, exist_ok=True)
        spatial_path = output_dir / "quadcopter_3d_trajectories.png"
        tracking_path = output_dir / "trajectory_tracking_errors.png"
        plot_spatial_trajectories(
            raw=raw,
            selections=selections,
            budgets=args.budgets,
            model_seed=args.model_seed,
            path=spatial_path,
        )
        plot_tracking_details(
            raw=raw,
            selections=selections,
            budgets=args.budgets,
            model_seed=args.model_seed,
            path=tracking_path,
        )
        episode_metrics: dict[str, Any] = {}
        for selection_name, selection in selections.items():
            episode = int(selection["episode_index"])
            episode_metrics[selection_name] = {}
            for budget in args.budgets:
                episode_metrics[selection_name][str(budget)] = {}
                for method, _, _ in METHODS:
                    trace = _trace_key(method, budget=budget, model_seed=args.model_seed)
                    state = _raw_array(raw, trace, "state")[episode]
                    reference = _raw_array(raw, trace, "reference")[episode]
                    error = state - reference
                    episode_metrics[selection_name][str(budget)][method] = {
                        "closed_loop_cost": float(
                            _raw_array(raw, trace, "total_closed_loop_cost")[episode]
                        ),
                        "position_rmse": float(
                            np.sqrt(np.mean(error[:, 3:6, 0] ** 2))
                        ),
                        "yaw_rmse": float(
                            np.sqrt(np.mean(error[:, 2, 0] ** 2))
                        ),
                        "final_recorded_position_error_norm": float(
                            np.linalg.norm(error[-1, 3:6, 0])
                        ),
                    }
    summary: dict[str, Any] = {
        "source_diagnostic_directory": str(args.diagnostic_dir),
        "evaluation_split": source_summary["evaluation_split"],
        "test_split_used": bool(source_summary["test_split_used"]),
        "paired_initial_states_references_and_disturbances": True,
        "budgets": list(args.budgets),
        "learned_model_seed": args.model_seed,
        "challenge_budget": args.challenge_budget,
        "challenge_quantile": args.challenge_quantile,
        "episode_selection_does_not_use_learned_outcomes": True,
        "selections": selections,
        "episode_metrics": episode_metrics,
        "interpretation": (
            "The 3D figure is a qualitative paired illustration. Aggregate "
            "closed-loop tables and confidence intervals remain the primary evidence."
        ),
        "artifacts": {
            "spatial_trajectory_plot": str(spatial_path),
            "tracking_error_plot": str(tracking_path),
        },
    }
    summary_file = output_dir / "trajectory_visualization_summary.json"
    summary["artifacts"]["summary_json"] = str(summary_file)
    with summary_file.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return output_dir, summary


def main() -> None:
    output_dir, summary = run_visualization(parse_args())
    for name, selection in summary["selections"].items():
        print(
            f"{name:14s}: episode {selection['episode_index']} "
            f"({selection['selection_rule']})"
        )
    print(f"Learned model seed: {summary['learned_model_seed']}")
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()

"""Quantify associations between QP coverage shift and MPC performance."""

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

from l2o.evaluation import (
    episode_bootstrap_interval,
    phase_masks,
    spearman_correlation,
    time_stratified_spearman,
)


DEFAULT_DIAGNOSTIC_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/"
    "validation_distribution_shift"
)
ANALYSIS_PHASES = ("all", "transient", "regulation")
ASSOCIATIONS = (
    "distance_vs_objective_gap",
    "distance_vs_absolute_objective_gap",
    "distance_vs_solver_residual",
    "episode_shift_vs_cost_ratio",
    "episode_shift_vs_position_rmse_ratio",
    "episode_shift_vs_yaw_rmse_ratio",
)
COLORS = {"pgd": "#1f77b4", "fista": "#ff7f0e", "learned": "#2ca02c"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic-dir", type=Path, default=DEFAULT_DIAGNOSTIC_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=92_001)
    return parser.parse_args()


def _phase_mask(control_horizon: int, phase: str) -> np.ndarray:
    if phase == "all":
        return np.ones(control_horizon, dtype=bool)
    return phase_masks(control_horizon)[phase].numpy()


def _trace_array(
    raw: np.lib.npyio.NpzFile,
    trace: str,
    metric: str,
) -> np.ndarray:
    key = f"{trace}__{metric}"
    if key not in raw:
        raise ValueError(f"Raw diagnostic is missing '{key}'.")
    return np.asarray(raw[key])


def _association_row(
    *,
    identity: dict[str, Any],
    phase: str,
    association: str,
    x: np.ndarray,
    y: np.ndarray,
    statistic: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    function = (
        spearman_correlation
        if statistic == "spearman"
        else time_stratified_spearman
    )
    estimate = function(x, y)
    lower, upper, valid_replicates = episode_bootstrap_interval(
        x,
        y,
        statistic=statistic,
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    return {
        "trace": identity["trace"],
        "method": identity["method"],
        "optimization_budget": identity["optimization_budget"],
        "model_seed": identity["model_seed"],
        "phase": phase,
        "association": association,
        "statistic": statistic,
        "spearman_rho": estimate,
        "bootstrap_95ci_lower": lower,
        "bootstrap_95ci_upper": upper,
        "bootstrap_valid_replicates": valid_replicates,
        "number_of_episodes": int(x.shape[0]),
        "number_of_control_times": int(x.shape[1]) if x.ndim == 2 else None,
    }


def compute_associations(
    *,
    summary: dict[str, Any],
    raw: np.lib.npyio.NpzFile,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Compute within-time QP and paired episode-level associations."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive.")
    identities = [
        row
        for row in summary["results"]
        if row["phase"] == "all" and row["method"] != "osqp"
    ]
    if not identities:
        raise ValueError("No approximate-controller traces were found.")
    control_horizon = int(summary["control_horizon"])
    osqp = {
        metric: _trace_array(raw, "osqp", metric)
        for metric in (
            "q_nearest_distance",
            "total_closed_loop_cost",
            "position_error",
            "yaw_error",
        )
    }
    rows: list[dict[str, Any]] = []
    episode_values: dict[str, dict[str, np.ndarray]] = {}
    row_seed = bootstrap_seed
    for identity in identities:
        trace = identity["trace"]
        arrays = {
            metric: _trace_array(raw, trace, metric)
            for metric in (
                "q_nearest_distance",
                "normalized_objective_gap",
                "absolute_objective_gap",
                "projected_gradient_residual",
                "total_closed_loop_cost",
                "position_error",
                "yaw_error",
            )
        }
        episode_values[trace] = {}
        for phase in ANALYSIS_PHASES:
            mask = _phase_mask(control_horizon, phase)
            distance = arrays["q_nearest_distance"][:, mask]
            for association, response in (
                (
                    "distance_vs_objective_gap",
                    arrays["normalized_objective_gap"][:, mask],
                ),
                (
                    "distance_vs_solver_residual",
                    arrays["projected_gradient_residual"][:, mask],
                ),
                (
                    "distance_vs_absolute_objective_gap",
                    arrays["absolute_objective_gap"][:, mask],
                ),
            ):
                rows.append(
                    _association_row(
                        identity=identity,
                        phase=phase,
                        association=association,
                        x=distance,
                        y=response,
                        statistic="time_stratified_spearman",
                        bootstrap_replicates=bootstrap_replicates,
                        bootstrap_seed=row_seed,
                    )
                )
                row_seed += 1

            osqp_distance = osqp["q_nearest_distance"][:, mask]
            episode_shift = np.median(distance, axis=1) / np.maximum(
                np.median(osqp_distance, axis=1), np.finfo(np.float64).tiny
            )
            cost_ratio = arrays["total_closed_loop_cost"] / np.maximum(
                osqp["total_closed_loop_cost"], np.finfo(np.float64).tiny
            )
            position_rmse = np.sqrt(
                np.mean(arrays["position_error"][:, mask] ** 2, axis=1)
            )
            osqp_position_rmse = np.sqrt(
                np.mean(osqp["position_error"][:, mask] ** 2, axis=1)
            )
            position_ratio = position_rmse / np.maximum(
                osqp_position_rmse, np.finfo(np.float64).tiny
            )
            yaw_rmse = np.sqrt(
                np.mean(arrays["yaw_error"][:, mask] ** 2, axis=1)
            )
            osqp_yaw_rmse = np.sqrt(
                np.mean(osqp["yaw_error"][:, mask] ** 2, axis=1)
            )
            yaw_ratio = yaw_rmse / np.maximum(
                osqp_yaw_rmse, np.finfo(np.float64).tiny
            )
            episode_values[trace][f"{phase}_shift_ratio"] = episode_shift
            episode_values[trace][f"{phase}_cost_ratio"] = cost_ratio
            episode_values[trace][f"{phase}_position_rmse_ratio"] = position_ratio
            episode_values[trace][f"{phase}_yaw_rmse_ratio"] = yaw_ratio
            for association, response in (
                ("episode_shift_vs_cost_ratio", cost_ratio),
                ("episode_shift_vs_position_rmse_ratio", position_ratio),
                ("episode_shift_vs_yaw_rmse_ratio", yaw_ratio),
            ):
                rows.append(
                    _association_row(
                        identity=identity,
                        phase=phase,
                        association=association,
                        x=episode_shift,
                        y=response,
                        statistic="spearman",
                        bootstrap_replicates=bootstrap_replicates,
                        bootstrap_seed=row_seed,
                    )
                )
                row_seed += 1
    return rows, episode_values


def compute_cross_configuration_associations(
    *,
    identities: list[dict[str, Any]],
    episode_values: dict[str, dict[str, np.ndarray]],
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Relate mean outcomes across the nine fixed method-budget settings."""

    grouped: list[dict[str, Any]] = []
    budgets = sorted({int(row["optimization_budget"]) for row in identities})
    for budget in budgets:
        for method in ("pgd", "fista", "learned"):
            matches = [
                row
                for row in identities
                if int(row["optimization_budget"]) == budget
                and row["method"] == method
            ]
            if not matches:
                continue
            arrays = {
                name: np.mean(
                    np.stack(
                        [episode_values[row["trace"]][name] for row in matches]
                    ),
                    axis=0,
                )
                for name in (
                    "regulation_shift_ratio",
                    "regulation_cost_ratio",
                    "regulation_position_rmse_ratio",
                    "regulation_yaw_rmse_ratio",
                )
            }
            grouped.append(
                {
                    "method": method,
                    "optimization_budget": budget,
                    "number_of_learned_seeds_averaged": len(matches),
                    **arrays,
                }
            )
    episode_count = len(grouped[0]["regulation_shift_ratio"])
    generator = np.random.default_rng(bootstrap_seed)
    results: list[dict[str, Any]] = []
    for outcome in (
        "regulation_cost_ratio",
        "regulation_position_rmse_ratio",
        "regulation_yaw_rmse_ratio",
    ):
        x = np.asarray(
            [np.mean(group["regulation_shift_ratio"]) for group in grouped]
        )
        y = np.asarray([np.mean(group[outcome]) for group in grouped])
        estimate = spearman_correlation(x, y)
        bootstrap: list[float] = []
        for _ in range(bootstrap_replicates):
            indices = generator.integers(0, episode_count, size=episode_count)
            sampled_x = np.asarray(
                [
                    np.mean(group["regulation_shift_ratio"][indices])
                    for group in grouped
                ]
            )
            sampled_y = np.asarray(
                [np.mean(group[outcome][indices]) for group in grouped]
            )
            value = spearman_correlation(sampled_x, sampled_y)
            if np.isfinite(value):
                bootstrap.append(value)
        lower, upper = np.quantile(bootstrap, (0.025, 0.975))
        results.append(
            {
                "association": f"configuration_shift_vs_{outcome}",
                "spearman_rho": estimate,
                "bootstrap_95ci_lower": float(lower),
                "bootstrap_95ci_upper": float(upper),
                "bootstrap_valid_replicates": len(bootstrap),
                "number_of_configurations": len(grouped),
                "bootstrap_unit": "paired episode shared across configurations",
            }
        )
    serializable_groups = [
        {
            "method": group["method"],
            "optimization_budget": group["optimization_budget"],
            "number_of_learned_seeds_averaged": group[
                "number_of_learned_seeds_averaged"
            ],
            "mean_regulation_shift_ratio": float(
                np.mean(group["regulation_shift_ratio"])
            ),
            "mean_closed_loop_cost_ratio": float(
                np.mean(group["regulation_cost_ratio"])
            ),
            "mean_regulation_position_rmse_ratio": float(
                np.mean(group["regulation_position_rmse_ratio"])
            ),
            "mean_regulation_yaw_rmse_ratio": float(
                np.mean(group["regulation_yaw_rmse_ratio"])
            ),
        }
        for group in grouped
    ]
    return results, serializable_groups


def _trace_label(row: dict[str, Any]) -> str:
    method = str(row["method"]).upper() if row["method"] != "learned" else "Learned"
    seed = f" s{row['model_seed']}" if row["model_seed"] is not None else ""
    return f"{method}-{row['optimization_budget']}{seed}"


def plot_association_forest(
    rows: list[dict[str, Any]],
    *,
    path: Path,
) -> None:
    selected = [row for row in rows if row["phase"] == "regulation"]
    figure, axes = plt.subplots(2, 3, figsize=(18.0, 10.0), sharex=True)
    titles = {
        "distance_vs_objective_gap": "QP distance vs objective gap",
        "distance_vs_solver_residual": "QP distance vs solver residual",
        "distance_vs_absolute_objective_gap": "QP distance vs absolute objective gap",
        "episode_shift_vs_cost_ratio": "Episode shift vs closed-loop cost ratio",
        "episode_shift_vs_position_rmse_ratio": (
            "Episode shift vs position-RMSE ratio"
        ),
        "episode_shift_vs_yaw_rmse_ratio": "Episode shift vs yaw-RMSE ratio",
    }
    for axis, association in zip(axes.flat, ASSOCIATIONS, strict=True):
        values = [row for row in selected if row["association"] == association]
        positions = np.arange(len(values))
        for position, row in zip(positions, values, strict=True):
            estimate = row["spearman_rho"]
            axis.errorbar(
                estimate,
                position,
                xerr=[
                    [estimate - row["bootstrap_95ci_lower"]],
                    [row["bootstrap_95ci_upper"] - estimate],
                ],
                fmt="o",
                color=COLORS[row["method"]],
                capsize=3,
            )
        axis.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        axis.set_xlim(-1.0, 1.0)
        axis.set_yticks(positions, [_trace_label(row) for row in values], fontsize=7)
        axis.invert_yaxis()
        axis.set_title(titles[association])
        axis.set_xlabel("Spearman rank association (95% episode bootstrap CI)")
        axis.grid(True, axis="x", alpha=0.25)
    figure.suptitle(
        "Regulation-phase association between training coverage and performance"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_episode_scatter(
    *,
    identities: list[dict[str, Any]],
    episode_values: dict[str, dict[str, np.ndarray]],
    path: Path,
) -> None:
    budgets = sorted({int(row["optimization_budget"]) for row in identities})
    figure, axes = plt.subplots(
        2,
        len(budgets),
        figsize=(5.0 * len(budgets), 8.0),
        squeeze=False,
        sharex="col",
    )
    for column, budget in enumerate(budgets):
        matching = [
            row for row in identities if int(row["optimization_budget"]) == budget
        ]
        labelled: set[str] = set()
        for identity in matching:
            trace = identity["trace"]
            values = episode_values[trace]
            method = identity["method"]
            label = (
                method.upper() if method != "learned" else "Learned (all seeds)"
            )
            shown_label = label if label not in labelled else None
            labelled.add(label)
            x = values["regulation_shift_ratio"]
            axes[0, column].scatter(
                x,
                values["regulation_cost_ratio"],
                s=18,
                alpha=0.35,
                color=COLORS[method],
                label=shown_label,
            )
            axes[1, column].scatter(
                x,
                values["regulation_position_rmse_ratio"],
                s=18,
                alpha=0.35,
                color=COLORS[method],
            )
        for axis in axes[:, column]:
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
            axis.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
            axis.grid(True, which="both", alpha=0.2)
            axis.set_xlabel("Regulation QP shift ratio vs paired OSQP")
        axes[0, column].set_title(f"Budget {budget}")
        axes[0, column].legend(fontsize=8)
    axes[0, 0].set_ylabel("Closed-loop cost / paired OSQP")
    axes[1, 0].set_ylabel("Regulation position RMSE / paired OSQP")
    figure.suptitle("Paired episode outcomes versus regulation-distribution shift")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_cross_configuration_association(
    configurations: list[dict[str, Any]],
    *,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    outcomes = (
        ("mean_closed_loop_cost_ratio", "Mean closed-loop cost / OSQP"),
        (
            "mean_regulation_position_rmse_ratio",
            "Mean regulation position RMSE / OSQP",
        ),
        ("mean_regulation_yaw_rmse_ratio", "Mean regulation yaw RMSE / OSQP"),
    )
    for axis, (outcome, ylabel) in zip(axes, outcomes, strict=True):
        for configuration in configurations:
            method = configuration["method"]
            budget = configuration["optimization_budget"]
            axis.scatter(
                configuration["mean_regulation_shift_ratio"],
                configuration[outcome],
                color=COLORS[method],
                s=55,
            )
            axis.annotate(
                f"{method.upper()}-{budget}",
                (
                    configuration["mean_regulation_shift_ratio"],
                    configuration[outcome],
                ),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        axis.set_xlabel("Mean regulation shift ratio vs OSQP")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.2)
    figure.suptitle("Association across fixed method-budget configurations")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_analysis(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    summary_path = args.diagnostic_dir / "summary.json"
    raw_path = args.diagnostic_dir / "raw_metrics.npz"
    with summary_path.open("r", encoding="utf-8") as stream:
        source_summary = json.load(stream)
    with np.load(raw_path) as raw:
        rows, episode_values = compute_associations(
            summary=source_summary,
            raw=raw,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
        )
    identities = [
        row
        for row in source_summary["results"]
        if row["phase"] == "all" and row["method"] != "osqp"
    ]
    configuration_results, configurations = (
        compute_cross_configuration_associations(
            identities=identities,
            episode_values=episode_values,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed + 10_000,
        )
    )
    output_dir = args.output_dir or args.diagnostic_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    forest_path = output_dir / "association_forest.png"
    scatter_path = output_dir / "association_scatter.png"
    configuration_path = output_dir / "configuration_association.png"
    plot_association_forest(rows, path=forest_path)
    plot_episode_scatter(
        identities=identities,
        episode_values=episode_values,
        path=scatter_path,
    )
    plot_cross_configuration_association(
        configurations, path=configuration_path
    )
    csv_path = output_dir / "association_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "source_diagnostic_directory": str(args.diagnostic_dir),
        "evaluation_split": source_summary["evaluation_split"],
        "test_split_used": bool(source_summary["test_split_used"]),
        "episode_count": int(source_summary["episode_count"]),
        "bootstrap_unit": "complete paired episode",
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "qp_association_definition": (
            "Spearman correlations across episodes are computed separately at "
            "each control time and then averaged; this controls for common "
            "time evolution. Confidence intervals resample complete episodes."
        ),
        "episode_association_definition": (
            "Spearman correlation across paired episode-level shift and outcome "
            "ratios relative to OSQP. Confidence intervals resample episodes."
        ),
        "causal_interpretation": False,
        "results": rows,
        "cross_configuration_results": configuration_results,
        "configurations": configurations,
        "artifacts": {
            "forest_plot": str(forest_path),
            "episode_scatter_plot": str(scatter_path),
            "configuration_plot": str(configuration_path),
            "metrics_csv": str(csv_path),
        },
    }
    json_path = output_dir / "association_summary.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    result["artifacts"]["summary_json"] = str(json_path)
    return output_dir, result


def main() -> None:
    output_dir, summary = run_analysis(parse_args())
    rows = [
        row
        for row in summary["results"]
        if row["phase"] == "regulation"
        and row["association"] == "episode_shift_vs_cost_ratio"
    ]
    print("Trace                 | rho shift/cost | 95% episode-bootstrap CI")
    print("----------------------+----------------+-------------------------")
    for row in rows:
        print(
            f"{row['trace']:21s} | "
            f"{row['spearman_rho']:14.3f} | "
            f"[{row['bootstrap_95ci_lower']:.3f}, "
            f"{row['bootstrap_95ci_upper']:.3f}]"
        )
    print("\nAcross the nine method-budget configurations:")
    for row in summary["cross_configuration_results"]:
        print(
            f"  {row['association']}: rho={row['spearman_rho']:.3f}, "
            f"95% CI [{row['bootstrap_95ci_lower']:.3f}, "
            f"{row['bootstrap_95ci_upper']:.3f}]"
        )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

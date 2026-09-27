"""Diagnose closed-loop QP shift relative to OSQP rollout training data."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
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

from experiments.mpc.evaluate_quadcopter_closed_loop import (
    _build_model,
    parse_budgets,
)
from experiments.mpc.run_quadcopter_rollout_multiseed import parse_seed_indices
from experiments.mpc.train_quadcopter_rollout_smoke import BASE_MODEL_SEED
from l2o.baselines import solve_mpc_batch_with_osqp
from l2o.evaluation import (
    PHASES,
    ClosedLoopMPCResult,
    CoverageReference,
    evaluate_coverage,
    fit_coverage_reference,
    phase_flat_mask,
    phase_masks,
    simulate_mpc_closed_loop,
)
from l2o.models import OptimizerFeatureScales
from l2o.tasks import MPCBatch, build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DEFAULT_DATASET_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_confirm/seed_83001"
)
DEFAULT_MODEL_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256"
)
COLORS = {"osqp": "black", "pgd": "#1f77b4", "fista": "#ff7f0e", "learned": "#2ca02c"}
LINESTYLES = ("-", "--", ":", "-.")


@dataclass(frozen=True)
class TraceIdentity:
    key: str
    method: str
    budget: int | None
    model_seed: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seed-indices", type=parse_seed_indices, default=(0, 1, 2))
    parser.add_argument("--budgets", type=parse_budgets, default=(5, 10, 20))
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Use the first N complete evaluation episodes (default: all).",
    )
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--distance-chunk-size", type=int, default=256)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser.parse_args()


def _checkpoint_path(model_root: Path, seed_index: int) -> Path:
    return model_root / f"seed_{BASE_MODEL_SEED + seed_index}" / "best.pt"


def _flatten_feature(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(values.shape[0] * values.shape[1], -1)


def _qp_features(
    problem,
    states: torch.Tensor,
    references: torch.Tensor,
) -> tuple[MPCBatch, torch.Tensor, torch.Tensor]:
    """Return a flat batch, its linear terms, and tracking-error features."""

    flat_states = _flatten_feature(states).reshape(-1, problem.state_dimension, 1)
    flat_references = _flatten_feature(references).reshape_as(flat_states)
    batch = MPCBatch(problem, flat_states, flat_references)
    return (
        batch,
        batch.linear_term.squeeze(-1),
        (flat_states - flat_references).squeeze(-1),
    )


def _fit_training_references(
    *,
    problem,
    dataset,
) -> dict[str, dict[str, CoverageReference]]:
    references = dataset.reference_states[:, None].expand(
        -1, dataset.control_horizon, -1, -1
    )
    _, q_features, error_features = _qp_features(
        problem, dataset.qp_states, references
    )
    fitted: dict[str, dict[str, CoverageReference]] = {}
    for phase in PHASES:
        mask = phase_flat_mask(
            episode_count=dataset.episode_count,
            control_horizon=dataset.control_horizon,
            phase=phase,
        )
        fitted[phase] = {
            "q": fit_coverage_reference(q_features[mask]),
            "tracking_error": fit_coverage_reference(error_features[mask]),
        }
    return fitted


def _trace_features(
    *,
    problem,
    result: ClosedLoopMPCResult,
    training_references: dict[str, dict[str, CoverageReference]],
    neighbors: int,
    chunk_size: int,
    compute_oracle: bool,
) -> dict[str, np.ndarray]:
    states = result.state_history[:-1].permute(1, 0, 2, 3).contiguous()
    references = result.reference_history[:-1].permute(1, 0, 2, 3).contiguous()
    episodes, control_horizon = states.shape[:2]
    batch, q_features, error_features = _qp_features(problem, states, references)

    arrays: dict[str, torch.Tensor] = {}
    for phase in PHASES:
        mask = phase_flat_mask(
            episode_count=episodes,
            control_horizon=control_horizon,
            phase=phase,
        )
        for feature_name, features in (
            ("q", q_features),
            ("tracking_error", error_features),
        ):
            coverage = evaluate_coverage(
                features[mask],
                training_references[phase][feature_name],
                neighbors=neighbors,
                chunk_size=chunk_size,
            )
            for metric, values in coverage.items():
                name = f"{feature_name}_{metric}"
                if name not in arrays:
                    arrays[name] = torch.empty(
                        episodes * control_horizon,
                        dtype=values.dtype,
                    )
                arrays[name][mask] = values.cpu()

    solver_objective = result.solver_objective_history.mT.contiguous()
    if compute_oracle:
        oracle = solve_mpc_batch_with_osqp(batch, polish=False)
        oracle_objective = oracle.objective.reshape(episodes, control_horizon)
    else:
        oracle_objective = solver_objective
    zero_objective = batch.objective(batch.initial_control()).reshape(
        episodes, control_horizon
    )
    initial_gap = (zero_objective - oracle_objective).clamp_min(0)
    absolute_gap = (solver_objective - oracle_objective).clamp_min(0)
    normalized_gap = absolute_gap / initial_gap.clamp_min(
        100.0 * torch.finfo(initial_gap.dtype).eps
    )
    tracking_error = states - references
    position_error = torch.linalg.vector_norm(
        tracking_error[:, :, 3:6], dim=(-2, -1)
    )
    yaw_error = tracking_error[:, :, 2, 0].abs()

    shaped = {
        name: values.reshape(episodes, control_horizon)
        for name, values in arrays.items()
    }
    shaped.update(
        {
            "state": states,
            "reference": references,
            "q_linear_term": q_features.reshape(
                episodes, control_horizon, problem.control_dimension
            ),
            "solver_initial_control": (
                result.solver_initial_control_history.permute(1, 0, 2, 3)
            ),
            "solver_planned_control": (
                result.solver_planned_control_history.permute(1, 0, 2, 3)
            ),
            "applied_control": result.control_history.permute(1, 0, 2, 3),
            "solver_objective": solver_objective,
            "oracle_objective": oracle_objective,
            "absolute_objective_gap": absolute_gap,
            "normalized_objective_gap": normalized_gap,
            "projected_gradient_residual": (
                result.solver_projected_gradient_residual_history.mT
            ),
            "stage_cost": result.stage_cost_history.mT,
            "position_error": position_error,
            "yaw_error": yaw_error,
            "total_closed_loop_cost": result.total_cost,
        }
    )
    return {name: value.detach().cpu().numpy() for name, value in shaped.items()}


def _run_traces(
    *,
    problem,
    initial_states: torch.Tensor,
    disturbances: torch.Tensor,
    reference_trajectory: torch.Tensor,
    checkpoints: list[tuple[int, Path, dict[str, Any]]],
    budgets: tuple[int, ...],
) -> list[tuple[TraceIdentity, ClosedLoopMPCResult]]:
    traces: list[tuple[TraceIdentity, ClosedLoopMPCResult]] = []
    with torch.no_grad():
        osqp = simulate_mpc_closed_loop(
            problem,
            initial_state=initial_states,
            disturbances=disturbances,
            optimization_budget=None,
            reference_trajectory=reference_trajectory,
            solver="osqp",
        )
        traces.append((TraceIdentity("osqp", "osqp", None, None), osqp))
        for budget in budgets:
            for method in ("pgd", "fista"):
                result = simulate_mpc_closed_loop(
                    problem,
                    initial_state=initial_states,
                    disturbances=disturbances,
                    optimization_budget=budget,
                    reference_trajectory=reference_trajectory,
                    solver=method,
                    warm_start=False,
                )
                traces.append(
                    (TraceIdentity(f"{method}_b{budget}", method, budget, None), result)
                )
        for model_seed, checkpoint_path, checkpoint in checkpoints:
            scaling = checkpoint.get("experiment_config", {}).get("feature_scaling")
            if not isinstance(scaling, dict) or scaling.get("mode") != "fixed_training_quantile":
                raise ValueError(f"Checkpoint lacks fixed training scales: {checkpoint_path}")
            feature_scales = OptimizerFeatureScales.from_dict(scaling["scales"])
            model = _build_model(checkpoint, problem.control_dimension)
            load_checkpoint(checkpoint_path, model=model, map_location="cpu")
            model.eval()
            for budget in budgets:
                result = simulate_mpc_closed_loop(
                    problem,
                    initial_state=initial_states,
                    disturbances=disturbances,
                    optimization_budget=budget,
                    reference_trajectory=reference_trajectory,
                    model=model,
                    normalize_features=False,
                    feature_scales=feature_scales,
                    solver="pgd",
                    warm_start=False,
                )
                key = f"learned_s{model_seed}_b{budget}"
                traces.append((TraceIdentity(key, "learned", budget, model_seed), result))
    return traces


def _quantile(values: np.ndarray, level: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), level))


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive.")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(replicates, len(values)))
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper)


def _phase_time_mask(control_horizon: int, phase: str) -> np.ndarray:
    return phase_masks(control_horizon)[phase].numpy()


def _episode_rows_and_summary(
    *,
    identities: list[TraceIdentity],
    trace_arrays: dict[str, dict[str, np.ndarray]],
    bootstrap_replicates: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    osqp_arrays = trace_arrays["osqp"]
    control_horizon = osqp_arrays["q_nearest_distance"].shape[1]
    episode_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    all_mask = np.ones(control_horizon, dtype=bool)
    phase_items = (("all", all_mask),) + tuple(
        (phase, _phase_time_mask(control_horizon, phase)) for phase in PHASES
    )
    for trace_index, identity in enumerate(identities):
        arrays = trace_arrays[identity.key]
        for phase, time_mask in phase_items:
            q_distance = arrays["q_nearest_distance"][:, time_mask]
            q_knn = arrays["q_mean_k_nearest_distance"][:, time_mask]
            q_outside = arrays["q_outside_envelope"][:, time_mask]
            error_distance = arrays["tracking_error_nearest_distance"][:, time_mask]
            normalized_gap = arrays["normalized_objective_gap"][:, time_mask]
            residual = arrays["projected_gradient_residual"][:, time_mask]
            per_episode_q = np.median(q_distance, axis=1)
            osqp_episode_q = np.median(
                osqp_arrays["q_nearest_distance"][:, time_mask], axis=1
            )
            shift_ratio = per_episode_q / np.maximum(
                osqp_episode_q, np.finfo(np.float64).tiny
            )
            ci_lower, ci_upper = _bootstrap_mean_ci(
                shift_ratio,
                replicates=bootstrap_replicates,
                seed=91_001 + trace_index,
            )
            summary_rows.append(
                {
                    "trace": identity.key,
                    "method": identity.method,
                    "optimization_budget": identity.budget,
                    "model_seed": identity.model_seed,
                    "phase": phase,
                    "number_of_qps": int(q_distance.size),
                    "q_nearest_distance_median": _quantile(q_distance, 0.5),
                    "q_nearest_distance_p95": _quantile(q_distance, 0.95),
                    "q_mean_k_nearest_distance_median": _quantile(q_knn, 0.5),
                    "tracking_error_nearest_distance_median": _quantile(error_distance, 0.5),
                    "q_outside_training_envelope_fraction": float(q_outside.mean()),
                    "normalized_objective_gap_median": _quantile(normalized_gap, 0.5),
                    "projected_gradient_residual_median": _quantile(residual, 0.5),
                    "episode_shift_ratio_mean": float(shift_ratio.mean()),
                    "episode_shift_ratio_95ci": [ci_lower, ci_upper],
                }
            )
        for episode in range(arrays["q_nearest_distance"].shape[0]):
            row: dict[str, Any] = {
                "trace": identity.key,
                "method": identity.method,
                "optimization_budget": identity.budget,
                "model_seed": identity.model_seed,
                "episode": episode,
                "total_closed_loop_cost": float(arrays["total_closed_loop_cost"][episode]),
                "position_rmse": float(np.sqrt(np.mean(arrays["position_error"][episode] ** 2))),
                "yaw_rmse": float(np.sqrt(np.mean(arrays["yaw_error"][episode] ** 2))),
            }
            for phase, time_mask in phase_items:
                q_episode = arrays["q_nearest_distance"][episode, time_mask]
                osqp_q_episode = osqp_arrays["q_nearest_distance"][episode, time_mask]
                row[f"{phase}_q_nearest_median"] = float(np.median(q_episode))
                row[f"{phase}_q_nearest_p95"] = _quantile(q_episode, 0.95)
                row[f"{phase}_q_outside_fraction"] = float(
                    arrays["q_outside_envelope"][episode, time_mask].mean()
                )
                row[f"{phase}_q_shift_ratio"] = float(
                    np.median(q_episode)
                    / max(float(np.median(osqp_q_episode)), np.finfo(np.float64).tiny)
                )
                row[f"{phase}_normalized_gap_median"] = float(
                    np.median(arrays["normalized_objective_gap"][episode, time_mask])
                )
            episode_rows.append(row)
    return episode_rows, summary_rows


def _group_traces(
    identities: list[TraceIdentity],
    trace_arrays: dict[str, dict[str, np.ndarray]],
) -> list[tuple[str, str, int | None, dict[str, np.ndarray]]]:
    groups: list[tuple[str, str, int | None, dict[str, np.ndarray]]] = []
    osqp = trace_arrays["osqp"]
    groups.append(("OSQP", "osqp", None, osqp))
    budgets = sorted({item.budget for item in identities if item.budget is not None})
    for budget in budgets:
        for method, label in (("pgd", "PGD"), ("fista", "FISTA"), ("learned", "Learned mean")):
            matches = [
                trace_arrays[item.key]
                for item in identities
                if item.method == method and item.budget == budget
            ]
            if not matches:
                continue
            combined = {
                name: (
                    np.mean(np.stack([entry[name] for entry in matches]), axis=0)
                    if method == "learned"
                    else matches[0][name]
                )
                for name in matches[0]
            }
            groups.append((f"{label}-{budget}", method, budget, combined))
    return groups


def _plot_occupancy(
    *,
    groups: list[tuple[str, str, int | None, dict[str, np.ndarray]]],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.0, 8.0))
    osqp = groups[0][3]
    boxplot_values: list[np.ndarray] = []
    boxplot_labels: list[str] = []
    boxplot_colors: list[str] = []
    for label, method, budget, arrays in groups:
        time = np.arange(arrays["q_nearest_distance"].shape[1])
        style = "-" if budget is None else LINESTYLES[sorted({g[2] for g in groups if g[2] is not None}).index(budget) % len(LINESTYLES)]
        color = COLORS[method]
        axes[0, 0].plot(time, np.median(arrays["q_nearest_distance"], axis=0), color=color, linestyle=style, label=label)
        axes[0, 1].plot(time, np.quantile(arrays["q_nearest_distance"], 0.95, axis=0), color=color, linestyle=style, label=label)
        axes[1, 0].plot(time, arrays["q_outside_envelope"].mean(axis=0), color=color, linestyle=style, label=label)
        if method != "osqp":
            episode_distance = np.median(arrays["q_nearest_distance"], axis=1)
            osqp_distance = np.median(osqp["q_nearest_distance"], axis=1)
            ratio = episode_distance / np.maximum(osqp_distance, np.finfo(np.float64).tiny)
            boxplot_values.append(ratio)
            boxplot_labels.append(label)
            boxplot_colors.append(color)
    boxplot = axes[1, 1].boxplot(
        boxplot_values,
        positions=np.arange(len(boxplot_values)),
        widths=0.6,
        patch_artist=True,
        medianprops={"color": "black"},
    )
    for box, color in zip(boxplot["boxes"], boxplot_colors, strict=True):
        box.set_facecolor(color)
        box.set_alpha(0.45)
    axes[0, 0].set_title("Median distance to phase-matched training QPs")
    axes[0, 1].set_title("95th-percentile distance")
    axes[1, 0].set_title("Outside 0.5%--99.5% training envelope")
    axes[1, 1].set_title("Per-episode shift relative to validation OSQP")
    axes[0, 0].set_ylabel("Standardized q-space distance")
    axes[0, 1].set_ylabel("Standardized q-space distance")
    axes[1, 0].set_ylabel("Fraction of episodes")
    axes[1, 1].set_ylabel("Median-distance ratio")
    axes[1, 1].set_xticks(
        np.arange(len(boxplot_labels)),
        boxplot_labels,
        rotation=45,
        ha="right",
    )
    axes[1, 1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
    for axis in axes.flat[:3]:
        axis.set_xlabel("Closed-loop control step")
    axes[0, 0].legend(fontsize=7, ncol=2)
    for axis in axes.flat[:3]:
        axis.axvline(0.5, color="0.45", linestyle=":", linewidth=1.0)
        axis.axvline(7.5, color="0.45", linestyle=":", linewidth=1.0)
    figure.suptitle("Closed-loop QP occupancy relative to OSQP rollout training data")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _binned_curve(x: np.ndarray, y: np.ndarray, bins: int = 6) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    centers: list[float] = []
    medians: list[float] = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (x >= lower) & (x <= upper if upper == edges[-1] else x < upper)
        if np.any(mask):
            centers.append(float(np.median(x[mask])))
            medians.append(float(np.median(y[mask])))
    return np.asarray(centers), np.asarray(medians)


def _plot_shift_performance(
    *,
    groups: list[tuple[str, str, int | None, dict[str, np.ndarray]]],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.0, 8.0))
    for label, method, budget, arrays in groups:
        if method == "osqp":
            continue
        color = COLORS[method]
        style = LINESTYLES[sorted({g[2] for g in groups if g[2] is not None}).index(budget) % len(LINESTYLES)]
        x_gap, y_gap = _binned_curve(arrays["q_nearest_distance"], arrays["normalized_objective_gap"])
        x_residual, y_residual = _binned_curve(arrays["q_nearest_distance"], arrays["projected_gradient_residual"])
        axes[0, 0].semilogy(x_gap, np.maximum(y_gap, np.finfo(float).tiny), color=color, linestyle=style, marker="o", label=label)
        axes[0, 1].semilogy(x_residual, np.maximum(y_residual, np.finfo(float).tiny), color=color, linestyle=style, marker="o", label=label)
        episode_distance = np.median(arrays["q_nearest_distance"], axis=1)
        axes[1, 0].scatter(episode_distance, arrays["total_closed_loop_cost"], color=color, alpha=0.35, s=14, label=label)
        episode_tracking = np.sqrt(np.mean(arrays["position_error"] ** 2, axis=1))
        axes[1, 1].scatter(episode_distance, episode_tracking, color=color, alpha=0.35, s=14, label=label)
    axes[0, 0].set_title("Optimization accuracy versus coverage")
    axes[0, 1].set_title("Stationarity versus coverage")
    axes[1, 0].set_title("Closed-loop cost versus coverage")
    axes[1, 1].set_title("Position tracking versus coverage")
    axes[0, 0].set_ylabel("Median normalized objective gap")
    axes[0, 1].set_ylabel("Median projected-gradient residual")
    axes[1, 0].set_ylabel("Total closed-loop cost")
    axes[1, 1].set_ylabel("Position RMSE")
    for axis in axes.flat:
        axis.set_xlabel("Standardized q-space nearest-training distance")
        axis.grid(True, which="both", alpha=0.25)
    axes[0, 0].legend(fontsize=7, ncol=2)
    figure.suptitle("Distribution shift and solver/control performance")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _reference_summary(reference: CoverageReference) -> dict[str, Any]:
    return {
        "number_of_training_qps": int(reference.standardized_samples.shape[0]),
        "feature_dimension": int(reference.standardized_samples.shape[1]),
        "mean": reference.mean.tolist(),
        "scale": reference.scale.tolist(),
        "lower_quantile_level": reference.lower_quantile_level,
        "upper_quantile_level": reference.upper_quantile_level,
        "standardized_lower_quantile": reference.lower_quantile.tolist(),
        "standardized_upper_quantile": reference.upper_quantile.tolist(),
    }


def run_diagnostic(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    if args.episodes is not None and args.episodes <= 0:
        raise ValueError("episodes must be positive when supplied.")
    if args.neighbors <= 0 or args.distance_chunk_size <= 0:
        raise ValueError("neighbors and distance_chunk_size must be positive.")
    checkpoint_entries: list[tuple[int, Path, dict[str, Any]]] = []
    for seed_index in args.seed_indices:
        path = _checkpoint_path(args.model_root, seed_index)
        checkpoint_entries.append((BASE_MODEL_SEED + seed_index, path, load_checkpoint(path, map_location="cpu")))
    first_config = checkpoint_entries[0][2]["experiment_config"]
    task = first_config["task"]
    for _, checkpoint_path, checkpoint in checkpoint_entries[1:]:
        if checkpoint["experiment_config"]["task"] != task:
            raise ValueError(
                f"Checkpoint task configuration does not match: {checkpoint_path}"
            )
    configured_dataset = Path(task["dataset_dir"])
    if configured_dataset.resolve() != args.dataset_dir.resolve():
        raise ValueError(
            f"Checkpoint dataset {configured_dataset} does not match {args.dataset_dir}."
        )
    problem = build_quadcopter_mpc_benchmark(
        horizon=int(task["prediction_horizon"]), dtype=torch.float64
    ).problem
    training_dataset, _ = load_rollout_dataset(args.dataset_dir / "train.pt", problem=problem)
    evaluation_dataset, evaluation_payload = load_rollout_dataset(
        args.dataset_dir / f"{args.evaluation_split}.pt", problem=problem
    )
    episode_count = evaluation_dataset.episode_count
    if args.episodes is not None:
        episode_count = min(args.episodes, episode_count)
    tensors = evaluation_payload["tensors"]
    initial_states = tensors["initial_states"][:episode_count].to(torch.float64)
    disturbances = tensors["disturbances"][:episode_count].to(torch.float64)
    references = tensors["reference_states"][:episode_count].to(torch.float64)
    required_steps = evaluation_dataset.control_horizon + problem.horizon
    reference_trajectory = references[:, None].expand(-1, required_steps, -1, -1)

    training_references = _fit_training_references(
        problem=problem, dataset=training_dataset
    )
    traces = _run_traces(
        problem=problem,
        initial_states=initial_states,
        disturbances=disturbances,
        reference_trajectory=reference_trajectory,
        checkpoints=checkpoint_entries,
        budgets=args.budgets,
    )
    identities = [identity for identity, _ in traces]
    trace_arrays: dict[str, dict[str, np.ndarray]] = {}
    for identity, result in traces:
        trace_arrays[identity.key] = _trace_features(
            problem=problem,
            result=result,
            training_references=training_references,
            neighbors=args.neighbors,
            chunk_size=args.distance_chunk_size,
            compute_oracle=identity.method != "osqp",
        )
    # The pairing invariant must hold exactly before any controller action.
    initial_q = trace_arrays["osqp"]["q_linear_term"][:, 0]
    for identity in identities[1:]:
        np.testing.assert_allclose(
            trace_arrays[identity.key]["q_linear_term"][:, 0],
            initial_q,
            rtol=0.0,
            atol=0.0,
        )

    episode_rows, summary_rows = _episode_rows_and_summary(
        identities=identities,
        trace_arrays=trace_arrays,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    output_dir = args.output_dir or args.model_root / f"{args.evaluation_split}_distribution_shift"
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = _group_traces(identities, trace_arrays)
    occupancy_path = output_dir / "occupancy_shift.png"
    performance_path = output_dir / "shift_vs_performance.png"
    _plot_occupancy(groups=groups, path=occupancy_path)
    _plot_shift_performance(groups=groups, path=performance_path)
    with (output_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)
    raw: dict[str, np.ndarray] = {}
    for identity in identities:
        for metric, values in trace_arrays[identity.key].items():
            raw[f"{identity.key}__{metric}"] = values
    np.savez_compressed(output_dir / "raw_metrics.npz", **raw)
    summary: dict[str, Any] = {
        "dataset_directory": str(args.dataset_dir),
        "evaluation_split": args.evaluation_split,
        "test_split_used": args.evaluation_split == "test",
        "training_split_used_only_for_calibration": True,
        "paired_initial_states_references_and_disturbances": True,
        "cold_start": True,
        "episode_count": episode_count,
        "control_horizon": evaluation_dataset.control_horizon,
        "prediction_horizon": problem.horizon,
        "budgets": list(args.budgets),
        "model_seeds": [entry[0] for entry in checkpoint_entries],
        "neighbors": args.neighbors,
        "bootstrap_replicates": args.bootstrap_replicates,
        "phase_definitions": {
            "initial": "time == 0",
            "transient": "1 <= time < 8",
            "regulation": "time >= 8",
        },
        "calibration": {
            phase: {
                name: _reference_summary(reference)
                for name, reference in feature_references.items()
            }
            for phase, feature_references in training_references.items()
        },
        "results": summary_rows,
        "artifacts": {
            "occupancy_plot": str(occupancy_path),
            "performance_plot": str(performance_path),
            "episode_metrics": str(output_dir / "episode_metrics.csv"),
            "raw_metrics": str(output_dir / "raw_metrics.npz"),
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return output_dir, summary


def main() -> None:
    output_dir, summary = run_diagnostic(parse_args())
    rows = [row for row in summary["results"] if row["phase"] == "all"]
    print("Trace                 | q-NN median | q-NN p95 | shift/OSQP | outside")
    print("----------------------+-------------+----------+------------+--------")
    for row in rows:
        print(
            f"{row['trace']:21s} | "
            f"{row['q_nearest_distance_median']:11.3f} | "
            f"{row['q_nearest_distance_p95']:8.3f} | "
            f"{row['episode_shift_ratio_mean']:10.3f} | "
            f"{row['q_outside_training_envelope_fraction']:7.3f}"
        )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

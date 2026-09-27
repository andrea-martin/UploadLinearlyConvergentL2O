"""Generate episode-disjoint constant-yaw QPs from OSQP closed-loop rollouts."""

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
import torch

from l2o.evaluation import simulate_mpc_closed_loop
from l2o.reproducibility import make_generator
from l2o.tasks import (
    MPCBatch,
    ROLLOUT_DATASET_SCHEMA_VERSION,
    QuadcopterTaskDistribution,
    build_quadcopter_mpc_benchmark,
    dataset_from_rollout_payload,
    generate_quadcopter_mpc_batch,
)


DEFAULT_OUTPUT_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_pilot/seed_83001"
)
SPLIT_SEEDS = {
    "train": {
        "initial_tasks": 83_101,
        "disturbances": 83_201,
        "noise_mask": 83_301,
    },
    "validation": {
        "initial_tasks": 84_101,
        "disturbances": 84_201,
        "noise_mask": 84_301,
    },
    "test": {
        "initial_tasks": 85_101,
        "disturbances": 85_201,
        "noise_mask": 85_301,
    },
}
DISTURBANCE_STANDARD_DEVIATION = (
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
)
QUANTILE_LEVELS = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-episodes", type=int, default=64)
    parser.add_argument("--validation-episodes", type=int, default=16)
    parser.add_argument("--test-episodes", type=int, default=16)
    parser.add_argument("--prediction-horizon", type=int, default=10)
    parser.add_argument("--control-horizon", type=int, default=30)
    parser.add_argument("--spread", type=float, default=1.0)
    parser.add_argument("--disturbance-scale", type=float, default=1.0)
    parser.add_argument(
        "--noise-free-fraction",
        type=float,
        default=0.25,
        help="Fraction of complete episodes with exactly zero disturbances.",
    )
    return parser.parse_args()


def _quantiles(values: torch.Tensor) -> dict[str, float]:
    flattened = values.detach().cpu().double().reshape(-1)
    levels = torch.tensor(QUANTILE_LEVELS, dtype=torch.float64)
    quantiles = torch.quantile(flattened, levels)
    return {
        f"{100.0 * level:g}%": float(value)
        for level, value in zip(QUANTILE_LEVELS, quantiles, strict=True)
    }


def _episode_time_view(
    values: torch.Tensor,
    *,
    episodes: int,
    control_horizon: int,
) -> torch.Tensor:
    return values.reshape(episodes, control_horizon)


def generate_split_payload(
    *,
    split: str,
    episode_count: int,
    prediction_horizon: int,
    control_horizon: int,
    spread: float,
    disturbance_scale: float,
    noise_free_fraction: float,
    seeds: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate one deterministic split and its distribution profile."""

    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test.")
    if episode_count <= 0:
        raise ValueError("episode_count must be positive.")
    if prediction_horizon <= 0 or control_horizon <= 0:
        raise ValueError("Prediction and control horizons must be positive.")
    if spread <= 0:
        raise ValueError("spread must be positive.")
    if disturbance_scale < 0:
        raise ValueError("disturbance_scale must be nonnegative.")
    if not 0.0 <= noise_free_fraction <= 1.0:
        raise ValueError("noise_free_fraction must lie in [0, 1].")
    required_seeds = {"initial_tasks", "disturbances", "noise_mask"}
    if set(seeds) != required_seeds:
        raise ValueError(f"seeds must have keys {sorted(required_seeds)}.")

    benchmark = build_quadcopter_mpc_benchmark(
        horizon=prediction_horizon,
        dtype=torch.float64,
    )
    initial_batch = generate_quadcopter_mpc_batch(
        benchmark,
        batch_size=episode_count,
        spread=spread,
        generator=make_generator(seeds["initial_tasks"]),
    )
    disturbance_std = torch.tensor(
        DISTURBANCE_STANDARD_DEVIATION,
        dtype=torch.float64,
    )
    disturbances = (
        disturbance_scale
        * disturbance_std[None, None, :, None]
        * torch.randn(
            episode_count,
            control_horizon,
            benchmark.problem.state_dimension,
            1,
            dtype=torch.float64,
            generator=make_generator(seeds["disturbances"]),
        )
    )
    noise_free_count = int(round(noise_free_fraction * episode_count))
    noise_free_mask = torch.zeros(episode_count, dtype=torch.bool)
    if noise_free_count:
        permutation = torch.randperm(
            episode_count,
            generator=make_generator(seeds["noise_mask"]),
        )
        noise_free_mask[permutation[:noise_free_count]] = True
        disturbances[noise_free_mask] = 0.0

    with torch.no_grad():
        rollout = simulate_mpc_closed_loop(
            benchmark.problem,
            initial_state=initial_batch.initial_state,
            disturbances=disturbances,
            optimization_budget=None,
            reference_state=initial_batch.effective_reference_state,
            solver="osqp",
        )
    qp_states = rollout.state_history[:-1].permute(1, 0, 2, 3).contiguous()
    state_history = rollout.state_history.permute(1, 0, 2, 3).contiguous()
    applied_controls = rollout.control_history.permute(1, 0, 2, 3).contiguous()
    oracle_controls = (
        rollout.solver_planned_control_history.permute(1, 0, 2, 3).contiguous()
    )
    oracle_objectives = rollout.solver_objective_history.mT.contiguous()
    oracle_residuals = (
        rollout.solver_projected_gradient_residual_history.mT.contiguous()
    )
    stage_costs = rollout.stage_cost_history.mT.contiguous()
    reference_states = initial_batch.effective_reference_state.contiguous()

    flat_states = qp_states.reshape(
        episode_count * control_horizon,
        benchmark.problem.state_dimension,
        1,
    )
    flat_references = reference_states[:, None].expand(
        -1,
        control_horizon,
        -1,
        -1,
    ).reshape_as(flat_states)
    flat_batch = MPCBatch(
        benchmark.problem,
        flat_states,
        flat_references,
    )
    flat_oracle_objective = oracle_objectives.reshape(-1)
    zero_control = flat_batch.initial_control()
    initial_objective_gap = (
        flat_batch.objective(zero_control) - flat_oracle_objective
    )
    step = 1.0 / benchmark.problem.smoothness
    initial_projected_gradient_residual = torch.linalg.vector_norm(
        zero_control
        - flat_batch.project(
            zero_control - step * flat_batch.gradient(zero_control)
        ),
        dim=(-2, -1),
    )
    tracking_error_norm = torch.linalg.vector_norm(
        qp_states - reference_states[:, None],
        dim=(-2, -1),
    )
    angular_rate_norm = torch.linalg.vector_norm(
        qp_states[:, :, 6:9],
        dim=(-2, -1),
    )
    oracle_first_action_norm = torch.linalg.vector_norm(
        oracle_controls[:, :, : benchmark.problem.input_dimension],
        dim=(-2, -1),
    )

    payload: dict[str, Any] = {
        "schema_version": ROLLOUT_DATASET_SCHEMA_VERSION,
        "metadata": {
            "split": split,
            "benchmark": "osqp_quadcopter_12_state_input_box",
            "reference_type": "constant_yaw",
            "cold_start_qps": True,
            "episode_count": episode_count,
            "qps_per_episode": control_horizon,
            "number_of_qps": episode_count * control_horizon,
            "prediction_horizon": prediction_horizon,
            "control_horizon": control_horizon,
            "state_dimension": benchmark.problem.state_dimension,
            "input_dimension": benchmark.problem.input_dimension,
            "control_dimension": benchmark.problem.control_dimension,
            "dtype": "float64",
            "spread": spread,
            "disturbance_scale": disturbance_scale,
            "disturbance_standard_deviation": (
                DISTURBANCE_STANDARD_DEVIATION
            ),
            "noise_free_fraction_requested": noise_free_fraction,
            "noise_free_episode_count": noise_free_count,
            "seeds": dict(seeds),
            "state_names": QuadcopterTaskDistribution.state_names,
            "tensor_layout": "episode_first",
        },
        "tensors": {
            "initial_states": initial_batch.initial_state.cpu(),
            "reference_states": reference_states.cpu(),
            "disturbances": disturbances.cpu(),
            "noise_free_mask": noise_free_mask.cpu(),
            "state_history": state_history.cpu(),
            "qp_states": qp_states.cpu(),
            "oracle_objectives": oracle_objectives.cpu(),
            "oracle_controls": oracle_controls.cpu(),
            "oracle_projected_gradient_residuals": oracle_residuals.cpu(),
            "applied_controls": applied_controls.cpu(),
            "stage_costs": stage_costs.cpu(),
            "terminal_costs": rollout.terminal_cost.cpu(),
            "total_closed_loop_costs": rollout.total_cost.cpu(),
            "initial_objective_gaps": _episode_time_view(
                initial_objective_gap,
                episodes=episode_count,
                control_horizon=control_horizon,
            ).cpu(),
            "initial_projected_gradient_residuals": _episode_time_view(
                initial_projected_gradient_residual,
                episodes=episode_count,
                control_horizon=control_horizon,
            ).cpu(),
            "tracking_error_norms": tracking_error_norm.cpu(),
            "angular_rate_norms": angular_rate_norm.cpu(),
            "oracle_first_action_norms": oracle_first_action_norm.cpu(),
        },
    }
    # Exercise the same validation path that future training will use.
    dataset = dataset_from_rollout_payload(
        payload,
        problem=benchmark.problem,
    )
    if len(dataset) != episode_count * control_horizon:
        raise RuntimeError("Generated rollout dataset has an invalid length.")

    profile = {
        "split": split,
        "episode_count": episode_count,
        "number_of_qps": len(dataset),
        "noise_free_episode_count": noise_free_count,
        "maximum_oracle_projected_gradient_residual": float(
            oracle_residuals.max()
        ),
        "maximum_oracle_input_violation": float(
            rollout.maximum_planned_input_violation.max()
        ),
        "nonpositive_initial_objective_gap_count": int(
            torch.count_nonzero(initial_objective_gap <= 0)
        ),
        "initial_objective_gap_quantiles": _quantiles(
            initial_objective_gap.clamp_min(0)
        ),
        "initial_projected_gradient_residual_quantiles": _quantiles(
            initial_projected_gradient_residual
        ),
        "tracking_error_norm_quantiles": _quantiles(tracking_error_norm),
        "angular_rate_norm_quantiles": _quantiles(angular_rate_norm),
        "oracle_first_action_norm_quantiles": _quantiles(
            oracle_first_action_norm
        ),
        "per_control_time": {
            "median_initial_objective_gap": torch.median(
                payload["tensors"]["initial_objective_gaps"],
                dim=0,
            ).values.tolist(),
            "median_initial_projected_gradient_residual": torch.median(
                payload["tensors"]["initial_projected_gradient_residuals"],
                dim=0,
            ).values.tolist(),
            "median_oracle_first_action_norm": torch.median(
                oracle_first_action_norm,
                dim=0,
            ).values.tolist(),
            "median_tracking_error_norm": torch.median(
                tracking_error_norm,
                dim=0,
            ).values.tolist(),
        },
    }
    return payload, profile


def plot_rollout_profiles(
    profiles: dict[str, dict[str, Any]],
    *,
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True)
    fields = (
        ("median_initial_objective_gap", "Median zero-start objective gap", True),
        (
            "median_initial_projected_gradient_residual",
            "Median initial projected-gradient residual",
            True,
        ),
        ("median_oracle_first_action_norm", "Median OSQP first-action norm", True),
        ("median_tracking_error_norm", "Median tracking-error norm", True),
    )
    colors = {
        "train": "#1f77b4",
        "validation": "#ff7f0e",
        "test": "#2ca02c",
    }
    for axis, (field, label, logarithmic) in zip(
        axes.flat,
        fields,
        strict=True,
    ):
        for split in ("train", "validation", "test"):
            values = np.asarray(
                profiles[split]["per_control_time"][field],
                dtype=np.float64,
            )
            if logarithmic:
                values = np.maximum(values, np.finfo(np.float64).tiny)
                axis.semilogy(values, color=colors[split], label=split)
            else:
                axis.plot(values, color=colors[split], label=split)
        axis.set_ylabel(label)
        axis.set_xlabel("Control step")
        axis.grid(True, which="both", alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle("Constant-yaw OSQP rollout dataset profile")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_generation(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    episode_counts = {
        "train": int(args.train_episodes),
        "validation": int(args.validation_episodes),
        "test": int(args.test_episodes),
    }
    output_dir = args.output_dir
    target_paths = {
        split: output_dir / f"{split}.pt"
        for split in ("train", "validation", "test")
    }
    summary_path = output_dir / "summary.json"
    profile_path = output_dir / "rollout_profile.png"
    existing = [
        path
        for path in (*target_paths.values(), summary_path, profile_path)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing rollout artifacts: "
            + ", ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation", "test"):
        payload, profile = generate_split_payload(
            split=split,
            episode_count=episode_counts[split],
            prediction_horizon=int(args.prediction_horizon),
            control_horizon=int(args.control_horizon),
            spread=float(args.spread),
            disturbance_scale=float(args.disturbance_scale),
            noise_free_fraction=float(args.noise_free_fraction),
            seeds=SPLIT_SEEDS[split],
        )
        torch.save(payload, target_paths[split])
        profiles[split] = profile

    summary = {
        "schema_version": ROLLOUT_DATASET_SCHEMA_VERSION,
        "episode_disjoint_splits": True,
        "reference_type": "constant_yaw",
        "prediction_horizon": int(args.prediction_horizon),
        "control_horizon": int(args.control_horizon),
        "spread": float(args.spread),
        "disturbance_scale": float(args.disturbance_scale),
        "noise_free_fraction": float(args.noise_free_fraction),
        "split_seeds": SPLIT_SEEDS,
        "profiles": profiles,
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_rollout_profiles(profiles, path=profile_path)
    return output_dir, summary


def main() -> None:
    args = parse_args()
    output_dir, summary = run_generation(args)
    print("Split      | Episodes | QPs  | Zero-noise | Nonpositive gaps")
    print("-----------+----------+------+------------+-----------------")
    for split in ("train", "validation", "test"):
        profile = summary["profiles"][split]
        print(
            f"{split:10s} | "
            f"{profile['episode_count']:8d} | "
            f"{profile['number_of_qps']:4d} | "
            f"{profile['noise_free_episode_count']:10d} | "
            f"{profile['nonpositive_initial_objective_gap_count']:16d}"
        )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

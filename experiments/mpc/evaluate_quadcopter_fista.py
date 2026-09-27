"""Validate learned FISTA against fixed PGD and FISTA on paired MPC episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

_cache = Path(tempfile.gettempdir()) / "l2o-matplotlib-cache"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.mpc.evaluate_quadcopter_closed_loop import _build_model, parse_budgets
from l2o.evaluation import simulate_mpc_closed_loop
from l2o.models import OptimizerFeatureScales
from l2o.rollouts import (
    rollout_augmented_fista,
    rollout_augmented_pgd,
    rollout_fista,
)
from l2o.tasks import MPCBatch, build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DEFAULT_CHECKPOINT = Path("outputs/mpc_quadcopter/learned_fista/seed_86001/best.pt")
DEFAULT_OUTPUT_DIR = Path("outputs/mpc_quadcopter/learned_fista/seed_86001/validation")
PHASES = ("initial", "transient", "regulation")
METHODS = (
    ("pgd", "PGD", "C0"),
    ("fista", "FISTA", "C1"),
    ("learned_fista", "Learned FISTA", "C2"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--budgets", type=parse_budgets, default=(0, 5, 10, 20, 50, 100, 200))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--control-steps", type=int, default=None)
    parser.add_argument("--qp-batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def _phase_masks(episodes: int, control_steps: int) -> dict[str, np.ndarray]:
    times = np.tile(np.arange(control_steps), episodes)
    return {
        "initial": times == 0,
        "transient": (times >= 1) & (times < min(8, control_steps)),
        "regulation": times >= 8,
    }


def _open_loop(
    *,
    dataset,
    initial_gaps: torch.Tensor,
    model,
    scales: OptimizerFeatureScales,
    budgets: tuple[int, ...],
    episodes: int,
    control_steps: int,
    qp_batch_size: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    problem = dataset.problem
    states = dataset.qp_states[:episodes, :control_steps].reshape(-1, problem.state_dimension, 1)
    references = dataset.reference_states[:episodes, None].expand(
        -1, control_steps, -1, -1
    ).reshape_as(states)
    optima = dataset.optimal_objectives[:episodes, :control_steps].reshape(-1)
    gaps = initial_gaps[:episodes, :control_steps].reshape(-1)
    selected: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in METHODS}
    indices = torch.as_tensor(budgets, dtype=torch.long)
    maximum_budget = max(budgets)
    with torch.no_grad():
        for start in range(0, len(states), qp_batch_size):
            stop = min(start + qp_batch_size, len(states))
            batch = MPCBatch(problem, states[start:stop], references[start:stop])
            if maximum_budget == 0:
                initial = batch.objective(batch.initial_control())[None]
                histories = {name: initial for name, _, _ in METHODS}
            else:
                pgd = rollout_augmented_pgd(batch, horizon=maximum_budget)
                fista = rollout_fista(batch, horizon=maximum_budget)
                learned = rollout_augmented_fista(
                    batch,
                    horizon=maximum_budget,
                    model=model,
                    normalize_features=False,
                    feature_scales=scales,
                )
                histories = {
                    "pgd": pgd.objective_history,
                    "fista": fista.objective_history,
                    "learned_fista": learned.objective_history,
                }
            for name, _, _ in METHODS:
                normalized = (
                    (histories[name][indices] - optima[start:stop][None])
                    / gaps[start:stop].clamp_min(torch.finfo(gaps.dtype).eps)[None]
                ).clamp_min(0)
                selected[name].append(normalized.cpu().numpy())
    arrays = {name: np.concatenate(chunks, axis=1) for name, chunks in selected.items()}
    masks = _phase_masks(episodes, control_steps)
    phase_summary = {}
    for phase, mask in masks.items():
        if not mask.any():
            continue
        rows = []
        for index, budget in enumerate(budgets):
            row = {"budget": int(budget), "number_of_qps": int(mask.sum())}
            for name, _, _ in METHODS:
                row[f"{name}_median_normalized_gap"] = float(
                    np.median(arrays[name][index, mask])
                )
            row["fraction_qps_learned_better_than_fista"] = float(
                np.mean(arrays["learned_fista"][index, mask] < arrays["fista"][index, mask])
            )
            rows.append(row)
        phase_summary[phase] = rows
    return phase_summary, arrays


def _closed_loop(
    *, problem, dataset, payload, model, scales, budgets, episodes, control_steps
) -> tuple[list[dict], dict[str, np.ndarray]]:
    tensors = payload["tensors"]
    initial_states = tensors["initial_states"][:episodes].to(problem.dynamics)
    disturbances = tensors["disturbances"][:episodes, :control_steps].to(problem.dynamics)
    references = dataset.reference_states[:episodes]
    with torch.no_grad():
        oracle = simulate_mpc_closed_loop(
            problem,
            initial_state=initial_states,
            disturbances=disturbances,
            optimization_budget=None,
            reference_state=references,
            solver="osqp",
        )
        oracle_cost = oracle.total_cost.cpu().numpy()
        arrays: dict[str, np.ndarray] = {"osqp_cost": oracle_cost}
        rows = []
        for budget in budgets:
            row = {"budget": int(budget)}
            results = {}
            for name, _, _ in METHODS:
                result = simulate_mpc_closed_loop(
                    problem,
                    initial_state=initial_states,
                    disturbances=disturbances,
                    optimization_budget=budget,
                    reference_state=references,
                    model=model if name == "learned_fista" else None,
                    normalize_features=False,
                    feature_scales=scales if name == "learned_fista" else None,
                    warm_start=False,
                    solver=name,
                )
                results[name] = result
                arrays[f"k{budget}_{name}_cost"] = result.total_cost.cpu().numpy()
                arrays[f"k{budget}_{name}_states"] = result.state_history.cpu().numpy()
                arrays[f"k{budget}_{name}_actions"] = result.control_history.cpu().numpy()
                row[f"{name}_mean_cost"] = float(result.total_cost.mean())
                row[f"{name}_cost_over_osqp"] = float(
                    result.total_cost.mean() / oracle.total_cost.mean()
                )
                row[f"{name}_maximum_input_violation"] = float(
                    result.maximum_planned_input_violation.max()
                )
            learned_cost = results["learned_fista"].total_cost
            fista_cost = results["fista"].total_cost
            row["fraction_episodes_learned_lower_cost_than_fista"] = float(
                (learned_cost < fista_cost).double().mean()
            )
            row["mean_paired_cost_ratio_learned_over_fista"] = float(
                (learned_cost / fista_cost).mean()
            )
            rows.append(row)
    return rows, arrays


def _plot(path: Path, budgets: tuple[int, ...], closed_rows: list[dict], phase_rows: dict) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for name, label, color in METHODS:
        axes[0, 0].semilogy(
            budgets,
            [row[f"{name}_cost_over_osqp"] for row in closed_rows],
            marker="o", color=color, label=label,
        )
    axes[0, 0].axhline(1.0, color="black", linestyle="--", label="Accurate OSQP")
    axes[0, 0].set_title("Paired closed-loop cost")
    axes[0, 0].set_ylabel("Mean cost / accurate OSQP")
    axes[0, 0].legend()
    for axis, phase in zip((axes[0, 1], axes[1, 0], axes[1, 1]), PHASES, strict=True):
        if phase not in phase_rows:
            axis.set_visible(False)
            continue
        for name, label, color in METHODS:
            values = [row[f"{name}_median_normalized_gap"] for row in phase_rows[phase]]
            axis.semilogy(
                budgets, np.maximum(values, np.finfo(np.float64).tiny),
                marker="o", color=color, label=label,
            )
        axis.set_title(f"Validation {phase} QPs")
        axis.set_ylabel("Median normalized objective gap")
    for axis in axes.flat:
        axis.set_xlabel("Iteration count")
        axis.grid(True, which="both", alpha=0.25)
    figure.suptitle("Per-iteration learned correction to standard FISTA")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_relative_to_fista(
    path: Path, budgets: tuple[int, ...], closed_rows: list[dict], phase_rows: dict
) -> None:
    """Make small early gains and later regressions visible on a common scale."""

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
    axes[0, 0].plot(
        budgets,
        [row["mean_paired_cost_ratio_learned_over_fista"] for row in closed_rows],
        marker="o", color="C2",
    )
    axes[0, 0].set_title("Paired closed-loop cost")
    axes[0, 0].set_ylabel("Mean paired cost ratio")
    for axis, phase in zip((axes[0, 1], axes[1, 0], axes[1, 1]), PHASES, strict=True):
        if phase not in phase_rows:
            axis.set_visible(False)
            continue
        ratios = [
            row["learned_fista_median_normalized_gap"]
            / max(row["fista_median_normalized_gap"], np.finfo(np.float64).tiny)
            for row in phase_rows[phase]
        ]
        axis.plot(budgets, ratios, marker="o", color="C2")
        axis.set_title(f"Validation {phase} QPs")
        axis.set_ylabel("Ratio of median objective gaps")
    for axis in axes.flat:
        if not axis.get_visible():
            continue
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
        axis.set_xlabel("Iteration count")
        axis.grid(alpha=0.25)
    figure.suptitle("Learned FISTA / standard FISTA (below 1 is better)")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> Path:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"{args.output_dir} is not empty.")
    if args.qp_batch_size <= 0 or args.threads <= 0:
        raise ValueError("QP batch size and threads must be positive.")
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    if config.get("optimizer_family") != "standard_fista_with_decaying_projected_correction":
        raise ValueError("Checkpoint is not a learned-FISTA checkpoint.")
    scaling = config["feature_scaling"]
    scales = OptimizerFeatureScales.from_dict(scaling["scales"])
    task = config["task"]
    problem = build_quadcopter_mpc_benchmark(
        horizon=int(task["prediction_horizon"]), dtype=torch.float64
    ).problem
    dataset, payload = load_rollout_dataset(
        Path(task["dataset_dir"]) / "validation.pt", problem=problem
    )
    episodes = dataset.episode_count if args.episodes is None else args.episodes
    control_steps = dataset.control_horizon if args.control_steps is None else args.control_steps
    if not 0 < episodes <= dataset.episode_count or not 0 < control_steps <= dataset.control_horizon:
        raise ValueError("Requested episodes or steps exceed the validation split.")
    model = _build_model(checkpoint, problem.control_dimension)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    phase_rows, open_arrays = _open_loop(
        dataset=dataset,
        initial_gaps=payload["tensors"]["initial_objective_gaps"],
        model=model,
        scales=scales,
        budgets=args.budgets,
        episodes=episodes,
        control_steps=control_steps,
        qp_batch_size=args.qp_batch_size,
    )
    closed_rows, closed_arrays = _closed_loop(
        problem=problem,
        dataset=dataset,
        payload=payload,
        model=model,
        scales=scales,
        budgets=args.budgets,
        episodes=episodes,
        control_steps=control_steps,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "evaluation_split": "validation",
        "test_split_used": False,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "dataset_validation_sha256": hashlib.sha256(
            (Path(task["dataset_dir"]) / "validation.pt").read_bytes()
        ).hexdigest(),
        "dataset_directory": task["dataset_dir"],
        "training_horizon": int(task["optimizer_horizon"]),
        "evaluation_episodes": episodes,
        "control_steps": control_steps,
        "cold_start_every_qp": True,
        "common_initial_states_references_and_disturbances": True,
        "methods": [name for name, _, _ in METHODS] + ["accurate_osqp"],
        "phase_definitions": {"initial": "t=0", "transient": "1<=t<8", "regulation": "t>=8"},
        "open_loop_by_phase": phase_rows,
        "closed_loop_by_budget": closed_rows,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "paired_results.npz",
        budgets=np.asarray(args.budgets, dtype=np.int64),
        initial_states=payload["tensors"]["initial_states"][:episodes].numpy(),
        reference_states=dataset.reference_states[:episodes].numpy(),
        disturbances=payload["tensors"]["disturbances"][:episodes, :control_steps].numpy(),
        **{f"{name}_normalized_gap": value for name, value in open_arrays.items()},
        **closed_arrays,
    )
    _plot(args.output_dir / "comparison.png", args.budgets, closed_rows, phase_rows)
    _plot_relative_to_fista(
        args.output_dir / "relative_to_fista.png", args.budgets, closed_rows, phase_rows
    )
    print(f"Saved validation comparison to {args.output_dir}", flush=True)
    return args.output_dir


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

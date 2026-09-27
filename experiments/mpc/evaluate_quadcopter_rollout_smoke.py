"""Evaluate rollout-trained learned PGD by QP phase and in closed loop."""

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

from experiments.mpc.evaluate_quadcopter_closed_loop import (
    _build_model,
    evaluate_paired_controllers,
    parse_budgets,
    summarize_results,
)
from l2o.models import OptimizerFeatureScales
from l2o.rollouts import rollout_augmented_pgd, rollout_fista
from l2o.tasks import MPCBatch, build_quadcopter_mpc_benchmark, load_rollout_dataset
from l2o.training import load_checkpoint


DEFAULT_CHECKPOINT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_learning_smoke/"
    "seed_86001/best.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--budgets", type=parse_budgets, default=(0, 5, 10, 20))
    return parser.parse_args()


def _phase_masks(
    *,
    episode_count: int,
    control_horizon: int,
) -> dict[str, torch.Tensor]:
    time = torch.arange(control_horizon).repeat(episode_count)
    transient_end = min(8, control_horizon)
    return {
        "initial": time == 0,
        "transient": (time >= 1) & (time < transient_end),
        "regulation": time >= transient_end,
    }


def _open_loop_phase_summary(
    *,
    batch: MPCBatch,
    optimal_objective: torch.Tensor,
    initial_gap: torch.Tensor,
    model,
    feature_scales: OptimizerFeatureScales,
    budgets: tuple[int, ...],
    episode_count: int,
    control_horizon: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    maximum_budget = budgets[-1]
    indices = torch.tensor(budgets, dtype=torch.long)
    with torch.no_grad():
        pgd = rollout_augmented_pgd(batch, horizon=maximum_budget)
        fista = rollout_fista(batch, horizon=maximum_budget)
        learned = rollout_augmented_pgd(
            batch,
            horizon=maximum_budget,
            model=model,
            normalize_features=False,
            feature_scales=feature_scales,
        )
    objectives = {
        "pgd": pgd.objective_history[indices],
        "fista": fista.objective_history[indices],
        "learned": learned.objective_history[indices],
    }
    normalized_gaps = {
        method: (
            (values - optimal_objective[None])
            / initial_gap.clamp_min(torch.finfo(initial_gap.dtype).eps)[None]
        ).clamp_min(0)
        for method, values in objectives.items()
    }
    masks = _phase_masks(
        episode_count=episode_count,
        control_horizon=control_horizon,
    )
    summary: dict[str, list[dict[str, float | int]]] = {}
    for phase, mask in masks.items():
        rows = []
        for budget_index, budget in enumerate(budgets):
            row: dict[str, float | int] = {
                "optimization_budget": budget,
                "number_of_qps": int(mask.sum()),
            }
            for method in ("pgd", "fista", "learned"):
                values = normalized_gaps[method][budget_index, mask]
                row[f"{method}_median_normalized_gap"] = float(
                    torch.median(values)
                )
            learned_values = normalized_gaps["learned"][budget_index, mask]
            fista_values = normalized_gaps["fista"][budget_index, mask]
            row["learned_beats_fista_fraction"] = float(
                torch.mean((learned_values < fista_values).double())
            )
            rows.append(row)
        summary[phase] = rows
    return summary, {
        f"{method}_normalized_gap": values.cpu().numpy()
        for method, values in normalized_gaps.items()
    }


def _plot_summary(
    *,
    budgets: np.ndarray,
    phase_summary: dict,
    closed_loop_summary: dict,
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    methods = (
        ("pgd", "PGD", "#1f77b4"),
        ("fista", "FISTA", "#ff7f0e"),
        ("learned", "Learned PGD", "#2ca02c"),
    )
    closed_rows = closed_loop_summary["results_by_budget"]
    for method, label, color in methods:
        ratios = [row[f"{method}_cost_over_osqp"] for row in closed_rows]
        axes[0, 0].semilogy(
            budgets,
            ratios,
            marker="o",
            color=color,
            label=label,
        )
    zero_indices = np.flatnonzero(budgets == 0)
    if zero_indices.size:
        zero_index = int(zero_indices[0])
        axes[0, 0].scatter(
            0,
            closed_rows[zero_index]["pgd_cost_over_osqp"],
            marker="x",
            s=55,
            linewidths=1.8,
            color="black",
            zorder=5,
            label="All methods at iteration 0",
        )
    axes[0, 0].axhline(1.0, color="black", linestyle="--", label="OSQP")
    axes[0, 0].set_title("Paired closed-loop regulation")
    axes[0, 0].set_ylabel("Mean cost / OSQP")
    axes[0, 0].legend()

    for axis, phase in zip(
        (axes[0, 1], axes[1, 0], axes[1, 1]),
        ("initial", "transient", "regulation"),
        strict=True,
    ):
        rows = phase_summary[phase]
        for method, label, color in methods:
            values = [
                row[f"{method}_median_normalized_gap"] for row in rows
            ]
            axis.semilogy(
                budgets,
                np.maximum(values, np.finfo(np.float64).tiny),
                marker="o",
                color=color,
                label=label,
            )
        if zero_indices.size:
            axis.scatter(
                0,
                rows[zero_index]["pgd_median_normalized_gap"],
                marker="x",
                s=55,
                linewidths=1.8,
                color="black",
                zorder=5,
            )
        axis.set_title(f"Held-out {phase} QPs")
        axis.set_ylabel("Median normalized objective gap")
    for axis in axes.flat:
        axis.set_xlabel("Optimizer iterations")
        axis.set_xlim(left=0)
        axis.grid(True, which="both", alpha=0.25)
    figure.suptitle("Rollout-trained learned-PGD smoke evaluation")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_evaluation(args: argparse.Namespace) -> tuple[Path, dict]:
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    scaling = config.get("feature_scaling")
    if not isinstance(scaling, dict) or scaling.get("mode") != "fixed_training_quantile":
        raise ValueError("Checkpoint does not contain fixed training feature scales.")
    feature_scales = OptimizerFeatureScales.from_dict(scaling["scales"])
    task = config["task"]
    problem = build_quadcopter_mpc_benchmark(
        horizon=int(task["prediction_horizon"]),
        dtype=torch.float64,
    ).problem
    dataset_dir = Path(task["dataset_dir"])
    dataset, payload = load_rollout_dataset(
        dataset_dir / f"{args.evaluation_split}.pt",
        problem=problem,
    )
    tensors = payload["tensors"]
    flat_states = dataset.qp_states.reshape(
        len(dataset),
        problem.state_dimension,
        1,
    )
    flat_references = dataset.reference_states[:, None].expand(
        -1,
        dataset.control_horizon,
        -1,
        -1,
    ).reshape_as(flat_states)
    batch = MPCBatch(problem, flat_states, flat_references)
    optimal_objective = dataset.optimal_objectives.reshape(-1)
    initial_gap = tensors["initial_objective_gaps"].reshape(-1).to(torch.float64)

    model = _build_model(checkpoint, problem.control_dimension)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    phase_summary, open_arrays = _open_loop_phase_summary(
        batch=batch,
        optimal_objective=optimal_objective,
        initial_gap=initial_gap,
        model=model,
        feature_scales=feature_scales,
        budgets=args.budgets,
        episode_count=dataset.episode_count,
        control_horizon=dataset.control_horizon,
    )

    reference_trajectory = dataset.reference_states[:, None].expand(
        -1,
        dataset.control_horizon + problem.horizon,
        -1,
        -1,
    )
    closed_arrays, osqp_arrays = evaluate_paired_controllers(
        problem=problem,
        initial_state=tensors["initial_states"].to(torch.float64),
        disturbances=tensors["disturbances"].to(torch.float64),
        reference_trajectory=reference_trajectory,
        model=model,
        budgets=args.budgets,
        normalize_features=False,
        feature_scales=feature_scales,
        warm_start=False,
    )
    budgets = np.asarray(args.budgets, dtype=np.int64)
    closed_summary = summarize_results(
        budgets=budgets,
        arrays=closed_arrays,
        osqp_arrays=osqp_arrays,
    )
    summary = {
        "evaluation_split": args.evaluation_split,
        "test_split_used": args.evaluation_split == "test",
        "feature_scaling": scaling,
        "phase_definitions": {
            "initial": "time == 0",
            "transient": "1 <= time < 8",
            "regulation": "time >= 8",
        },
        "open_loop_by_phase": phase_summary,
        "closed_loop": closed_summary,
    }
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.checkpoint.parent / f"{args.evaluation_split}_rollout_evaluation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    np.savez_compressed(
        output_dir / "raw_metrics.npz",
        budgets=budgets,
        **open_arrays,
        **closed_arrays,
        **{f"osqp_{name}": value for name, value in osqp_arrays.items()},
    )
    _plot_summary(
        budgets=budgets,
        phase_summary=phase_summary,
        closed_loop_summary=closed_summary,
        path=output_dir / "rollout_smoke_evaluation.png",
    )
    return output_dir, summary


def main() -> None:
    args = parse_args()
    output_dir, summary = run_evaluation(args)
    print("Budget | PGD/OSQP | FISTA/OSQP | Learned/OSQP")
    print("-------+----------+------------+-------------")
    for row in summary["closed_loop"]["results_by_budget"]:
        print(
            f"{row['optimization_budget']:6d} | "
            f"{row['pgd_cost_over_osqp']:8.3f} | "
            f"{row['fista_cost_over_osqp']:10.3f} | "
            f"{row['learned_cost_over_osqp']:11.3f}"
        )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

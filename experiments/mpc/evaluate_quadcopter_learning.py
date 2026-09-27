"""Evaluate learned PGD against PGD and FISTA on fixed quadcopter tasks."""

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

from experiments.mpc.evaluate_closed_loop import parse_budgets
from experiments.mpc.profile_quadcopter_distribution import build_task_splits
from l2o.baselines import solve_mpc_batch_with_osqp
from l2o.metrics import read_metric_records
from l2o.models import RecurrentAugmentation
from l2o.reproducibility import make_generator
from l2o.rollouts import rollout_augmented_pgd, rollout_fista
from l2o.tasks import (
    build_quadcopter_mpc_benchmark,
    generate_quadcopter_mpc_batch,
)
from l2o.training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 1, 2, 5, 10, 20, 50, 100, 200),
    )
    parser.add_argument(
        "--evaluation-spread",
        type=float,
        default=None,
        help="Override the checkpoint split spread on a diagnostic stream.",
    )
    parser.add_argument(
        "--evaluation-task-seed",
        type=int,
        default=None,
        help="Use a new validation-only task stream with this seed.",
    )
    parser.add_argument(
        "--evaluation-size",
        type=int,
        default=None,
        help="Task count for a new validation-only diagnostic stream.",
    )
    return parser.parse_args()


def _normalized_gap_history(
    objective_history: torch.Tensor,
    *,
    optimal_objective: torch.Tensor,
    initial_gap: torch.Tensor,
) -> np.ndarray:
    return (
        ((objective_history - optimal_objective) / initial_gap)
        .clamp_min(0)
        .cpu()
        .numpy()
    )


def summarize_evaluation(
    *,
    budgets: np.ndarray,
    gaps: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    violations: dict[str, np.ndarray],
    envelope_violation: np.ndarray,
    training_horizon: int,
    training_metrics_path: Path,
) -> dict:
    rows = []
    for index, budget in enumerate(budgets):
        row = {"optimization_budget": int(budget)}
        for method in ("pgd", "fista", "learned"):
            gap = gaps[method][index]
            row.update(
                {
                    f"{method}_mean_normalized_gap": float(gap.mean()),
                    f"{method}_median_normalized_gap": float(np.median(gap)),
                    f"{method}_gap_quantile_10": float(np.quantile(gap, 0.1)),
                    f"{method}_gap_quantile_90": float(np.quantile(gap, 0.9)),
                    f"{method}_mean_projected_gradient_residual": float(
                        residuals[method][index].mean()
                    ),
                    f"{method}_maximum_constraint_violation": float(
                        violations[method][index].max()
                    ),
                }
            )
        row["learned_maximum_envelope_violation"] = float(
            envelope_violation[index]
        )
        rows.append(row)

    records = list(read_metric_records(training_metrics_path))
    validation = [record for record in records if record.split == "validation"]
    if not validation:
        raise RuntimeError("Training metrics contain no validation records.")
    validation_losses = [record.metrics["meta_loss"] for record in validation]
    short_rows = [
        row
        for row in rows
        if 0 < row["optimization_budget"] <= training_horizon
    ]
    return {
        "number_of_tasks": int(gaps["pgd"].shape[1]),
        "training_horizon": training_horizon,
        "training_validation_initial_loss": validation_losses[0],
        "training_validation_final_loss": validation_losses[-1],
        "training_validation_best_loss": min(validation_losses),
        "training_validation_loss_decreased": (
            validation_losses[-1] < validation_losses[0]
        ),
        "all_methods_feasible": all(
            row[f"{method}_maximum_constraint_violation"] <= 1e-12
            for row in rows
            for method in ("pgd", "fista", "learned")
        ),
        "learned_envelope_respected": all(
            row["learned_maximum_envelope_violation"] <= 1e-12
            for row in rows
        ),
        "learned_beats_pgd_at_a_short_budget": any(
            row["learned_median_normalized_gap"]
            < row["pgd_median_normalized_gap"]
            for row in short_rows
        ),
        "learned_beats_fista_at_a_short_budget": any(
            row["learned_median_normalized_gap"]
            < row["fista_median_normalized_gap"]
            for row in short_rows
        ),
        "results_by_budget": rows,
    }


def plot_evaluation(
    *,
    budgets: np.ndarray,
    gaps: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    path: Path,
) -> None:
    epsilon = np.finfo(np.float64).tiny
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))
    for method, label, color in (
        ("pgd", "PGD", "#1f77b4"),
        ("fista", "FISTA", "#2ca02c"),
        ("learned", "Learned PGD", "#d62728"),
    ):
        gap = gaps[method]
        median = np.maximum(np.median(gap, axis=1), epsilon)
        lower = np.maximum(np.quantile(gap, 0.1, axis=1), epsilon)
        upper = np.maximum(np.quantile(gap, 0.9, axis=1), epsilon)
        axes[0].semilogy(
            budgets,
            median,
            marker="o",
            color=color,
            label=label,
        )
        axes[0].fill_between(
            budgets, lower, upper, color=color, alpha=0.14
        )

        residual = residuals[method]
        median_residual = np.maximum(np.median(residual, axis=1), epsilon)
        lower_residual = np.maximum(
            np.quantile(residual, 0.1, axis=1), epsilon
        )
        upper_residual = np.maximum(
            np.quantile(residual, 0.9, axis=1), epsilon
        )
        axes[1].semilogy(
            budgets,
            median_residual,
            marker="o",
            color=color,
            label=label,
        )
        axes[1].fill_between(
            budgets,
            lower_residual,
            upper_residual,
            color=color,
            alpha=0.14,
        )
    axes[0].set_xlabel("Optimization iterations")
    axes[0].set_ylabel("Median normalized objective gap to OSQP")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend()
    axes[1].set_xlabel("Optimization iterations")
    axes[1].set_ylabel("Median projected-gradient residual")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend()
    figure.suptitle("Quadcopter cold-start learned-PGD evaluation")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_training_curve(metrics_path: Path, path: Path) -> None:
    records = list(read_metric_records(metrics_path))
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for split, label, color in (
        ("train", "Train", "#1f77b4"),
        ("validation", "Validation", "#ff7f0e"),
    ):
        selected = [record for record in records if record.split == split]
        axis.plot(
            [record.epoch + 1 for record in selected],
            [record.metrics["meta_loss"] for record in selected],
            marker="o",
            color=color,
            label=label,
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean normalized trajectory loss")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_evaluation(
    *,
    checkpoint_path: Path,
    output_dir: Path | None,
    evaluation_split: str,
    budgets: tuple[int, ...],
    evaluation_spread: float | None = None,
    evaluation_task_seed: int | None = None,
    evaluation_size: int | None = None,
) -> dict:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    model_config = config["model"]
    training = config["training"]
    seeds = config["seeds"]
    distribution_name = task.get("task_distribution")
    if distribution_name != "bounded_osqp_yaw_v1":
        raise ValueError(
            "This checkpoint was not trained with the current bounded OSQP "
            "yaw distribution. Train a new checkpoint before evaluating it."
        )
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be validation or test.")
    if not budgets or budgets[-1] <= 0:
        raise ValueError("At least one positive evaluation budget is required.")
    if evaluation_spread is not None and evaluation_spread <= 0:
        raise ValueError("evaluation_spread must be positive.")
    if evaluation_size is not None and evaluation_size <= 0:
        raise ValueError("evaluation_size must be positive.")
    uses_diagnostic_stream = any(
        value is not None
        for value in (
            evaluation_spread,
            evaluation_task_seed,
            evaluation_size,
        )
    )
    if uses_diagnostic_stream and evaluation_split != "validation":
        raise ValueError(
            "Diagnostic task overrides are validation-only; the reserved test "
            "split cannot be modified."
        )
    destination = (
        output_dir
        if output_dir is not None
        else checkpoint_path.parent / f"{evaluation_split}_evaluation"
    )
    destination.mkdir(parents=True, exist_ok=True)

    sizes = {
        "train": int(task["train_size"]),
        "validation": int(task["validation_size"]),
        "test": int(task["test_size"]),
    }
    spreads = {
        "train": float(task["train_spread"]),
        "validation": float(task["validation_spread"]),
        "test": float(task["test_spread"]),
    }
    split_seeds = {
        "train": int(seeds["train_tasks"]),
        "validation": int(seeds["validation_tasks"]),
        "test": int(seeds["test_tasks"]),
    }
    if uses_diagnostic_stream:
        diagnostic_spread = (
            spreads["validation"]
            if evaluation_spread is None
            else float(evaluation_spread)
        )
        diagnostic_seed = (
            split_seeds["validation"]
            if evaluation_task_seed is None
            else int(evaluation_task_seed)
        )
        diagnostic_size = (
            sizes["validation"]
            if evaluation_size is None
            else int(evaluation_size)
        )
        benchmark = build_quadcopter_mpc_benchmark(
            horizon=int(task["prediction_horizon"]),
            dtype=torch.float64,
        )
        batch = generate_quadcopter_mpc_batch(
            benchmark,
            batch_size=diagnostic_size,
            spread=diagnostic_spread,
            generator=make_generator(diagnostic_seed),
        )
        evaluated_spread = diagnostic_spread
        evaluated_seed = diagnostic_seed
        task_source = "diagnostic_validation_stream"
    else:
        splits, _ = build_task_splits(
            prediction_horizon=int(task["prediction_horizon"]),
            sizes=sizes,
            spreads=spreads,
            seeds=split_seeds,
        )
        batch = splits[evaluation_split]
        evaluated_spread = spreads[evaluation_split]
        evaluated_seed = split_seeds[evaluation_split]
        task_source = "checkpoint_split"
    with torch.no_grad():
        oracle = solve_mpc_batch_with_osqp(batch)
    initial_gap = batch.objective(batch.initial_control()) - oracle.objective

    dimension = batch.problem.control_dimension
    dtype = torch.float64 if training["dtype"] == "float64" else torch.float32
    model = RecurrentAugmentation(
        input_size=2 * dimension + 1,
        hidden_size=int(model_config["hidden_size"]),
        output_size=dimension,
        polynomial_degree=int(model_config["polynomial_degree"]),
        gamma=float(model_config["gamma"]),
        initial_coefficients=tuple(model_config["initial_coefficients"]),
        learn_initial_state=bool(model_config["learn_initial_state"]),
    ).to(dtype=dtype)
    load_checkpoint(checkpoint_path, model=model, map_location="cpu")
    model.eval()

    maximum_budget = budgets[-1]
    indices = torch.tensor(budgets, dtype=torch.long)
    with torch.no_grad():
        pgd = rollout_augmented_pgd(batch, horizon=maximum_budget)
        fista = rollout_fista(batch, horizon=maximum_budget)
        learned = rollout_augmented_pgd(
            batch,
            horizon=maximum_budget,
            model=model,
            normalize_features=bool(model_config["normalize_features"]),
        )

    histories = {
        "pgd": pgd.objective_history,
        "fista": fista.objective_history,
        "learned": learned.objective_history,
    }
    gaps = {
        method: _normalized_gap_history(
            history.index_select(0, indices),
            optimal_objective=oracle.objective,
            initial_gap=initial_gap,
        )
        for method, history in histories.items()
    }
    residuals = {
        "pgd": pgd.projected_gradient_residual_history.index_select(
            0, indices
        ).cpu().numpy(),
        "fista": fista.projected_gradient_residual_history.index_select(
            0, indices
        ).cpu().numpy(),
        "learned": learned.projected_gradient_residual_history.index_select(
            0, indices
        ).cpu().numpy(),
    }
    violations = {
        "pgd": pgd.maximum_violation_history.index_select(0, indices)
        .cpu()
        .numpy(),
        "fista": fista.maximum_violation_history.index_select(0, indices)
        .cpu()
        .numpy(),
        "learned": learned.maximum_violation_history.index_select(0, indices)
        .cpu()
        .numpy(),
    }
    envelope_violation = []
    for budget in budgets:
        if budget == 0:
            envelope_violation.append(0.0)
        else:
            violation = (
                learned.augmentation_norm_history[:budget]
                - learned.envelope_history[:budget]
            ).clamp_min(0)
            envelope_violation.append(float(violation.max()))
    envelope_violation_array = np.asarray(envelope_violation)

    training_metrics_path = checkpoint_path.parent / "metrics.jsonl"
    summary = summarize_evaluation(
        budgets=np.asarray(budgets),
        gaps=gaps,
        residuals=residuals,
        violations=violations,
        envelope_violation=envelope_violation_array,
        training_horizon=int(task["optimizer_horizon"]),
        training_metrics_path=training_metrics_path,
    )
    summary.update(
        {
            "evaluation_split": evaluation_split,
            "split_spread": evaluated_spread,
            "evaluation_task_seed": evaluated_seed,
            "task_source": task_source,
            "test_split_used": evaluation_split == "test",
            "checkpoint": str(checkpoint_path),
        }
    )
    arrays = {
        "budgets": np.asarray(budgets),
        "osqp_objective": oracle.objective.cpu().numpy(),
        "learned_envelope_violation": envelope_violation_array,
    }
    for method in ("pgd", "fista", "learned"):
        arrays[f"{method}_normalized_objective_gap"] = gaps[method]
        arrays[f"{method}_projected_gradient_residual"] = residuals[method]
        arrays[f"{method}_maximum_violation"] = violations[method]
    raw_path = destination / "learning_evaluation.npz"
    np.savez_compressed(raw_path, **arrays)
    summary_path = destination / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_path = destination / "learned_vs_baselines.png"
    plot_evaluation(
        budgets=np.asarray(budgets),
        gaps=gaps,
        residuals=residuals,
        path=plot_path,
    )
    training_plot_path = destination / "training_curve.png"
    plot_training_curve(training_metrics_path, training_plot_path)
    summary["raw_path"] = str(raw_path)
    summary["summary_path"] = str(summary_path)
    summary["plot_path"] = str(plot_path)
    summary["training_plot_path"] = str(training_plot_path)
    return summary


def main() -> None:
    args = parse_args()
    summary = run_evaluation(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        evaluation_split=args.evaluation_split,
        budgets=args.budgets,
        evaluation_spread=args.evaluation_spread,
        evaluation_task_seed=args.evaluation_task_seed,
        evaluation_size=args.evaluation_size,
    )
    print(
        "Quadcopter learned-PGD validation checks\n"
        f"  evaluation split:              {summary['evaluation_split']}\n"
        f"  validation loss decreased:     "
        f"{summary['training_validation_loss_decreased']}\n"
        f"  all methods feasible:          {summary['all_methods_feasible']}\n"
        f"  learned envelope respected:    "
        f"{summary['learned_envelope_respected']}\n"
        f"  learned beats PGD short:       "
        f"{summary['learned_beats_pgd_at_a_short_budget']}\n"
        f"  learned beats FISTA short:     "
        f"{summary['learned_beats_fista_at_a_short_budget']}"
    )
    print("\nBudget | PGD median | FISTA median | learned median")
    print("-------+------------+--------------+---------------")
    for row in summary["results_by_budget"]:
        print(
            f"{row['optimization_budget']:6d} | "
            f"{row['pgd_median_normalized_gap']:10.4e} | "
            f"{row['fista_median_normalized_gap']:12.4e} | "
            f"{row['learned_median_normalized_gap']:13.4e}"
        )
    print(
        f"\nPerformance plot: {summary['plot_path']}\n"
        f"Training plot:    {summary['training_plot_path']}\n"
        f"Raw values:       {summary['raw_path']}\n"
        f"Summary JSON:     {summary['summary_path']}"
    )


if __name__ == "__main__":
    main()

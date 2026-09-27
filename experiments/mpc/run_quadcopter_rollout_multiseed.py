"""Train and validate rollout-distributed quadcopter models across seeds."""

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
from experiments.mpc.evaluate_quadcopter_rollout_smoke import run_evaluation
from experiments.mpc.train_quadcopter_rollout_smoke import (
    BASE_MODEL_SEED,
    build_config,
    run_training,
)
from l2o.training import load_checkpoint


DEFAULT_DATASET_DIR = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_confirm/seed_83001"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256"
)
PHASES = ("initial", "transient", "regulation")


def parse_seed_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Seed indices must be comma-separated integers."
        ) from error
    if not indices or any(index < 0 for index in indices):
        raise argparse.ArgumentTypeError(
            "Seed indices must be nonnegative."
        )
    if len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("Seed indices must be unique.")
    return tuple(sorted(indices))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--seed-indices",
        type=parse_seed_indices,
        default=(0, 1, 2),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--optimizer-horizon", type=int, default=20,
        help="Training unroll length; validation budgets are specified separately.",
    )
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 5, 10, 20, 50, 100, 200),
    )
    parser.add_argument(
        "--reuse-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse complete runs and resume incomplete runs (default).",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Save the three trained checkpoints now; run validation separately later.",
    )
    return parser.parse_args()


def _run_directory(output_root: Path, seed_index: int) -> Path:
    return output_root / f"seed_{BASE_MODEL_SEED + seed_index}"


def _validate_reusable_checkpoint(
    checkpoint_path: Path,
    expected_config: dict[str, Any],
) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    saved = checkpoint["experiment_config"]
    for key in ("task", "model", "training", "seeds"):
        if saved[key] != expected_config[key]:
            raise ValueError(
                f"Existing checkpoint {checkpoint_path} has a different "
                f"{key} configuration and cannot be reused."
            )
    return checkpoint


def _select_or_train(
    *,
    config,
    reuse_existing: bool,
) -> tuple[Path, str]:
    best_path = config.output_dir / "best.pt"
    latest_path = config.output_dir / "latest.pt"
    if reuse_existing and latest_path.exists():
        latest = _validate_reusable_checkpoint(latest_path, config.to_dict())
        completed_epochs = int(latest["epoch"]) + 1
        if completed_epochs >= config.training.epochs:
            if not best_path.exists():
                raise FileNotFoundError(
                    f"Completed run is missing {best_path}."
                )
            _validate_reusable_checkpoint(best_path, config.to_dict())
            return best_path, "reused_complete"
        return (
            run_training(config, resume_from=latest_path),
            f"resumed_from_epoch_{completed_epochs}",
        )
    if reuse_existing and best_path.exists():
        best = _validate_reusable_checkpoint(best_path, config.to_dict())
        if int(best["epoch"]) + 1 >= config.training.epochs:
            return best_path, "reused_complete"
    return run_training(config), "trained"


def _mean_and_sample_std(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def aggregate_seed_summaries(seed_records: list[dict[str, Any]]) -> tuple[dict, dict]:
    if not seed_records:
        raise ValueError("At least one seed result is required.")
    summaries = [record["evaluation_summary"] for record in seed_records]
    reference = summaries[0]
    reference_rows = reference["closed_loop"]["results_by_budget"]
    budgets = np.asarray(
        [row["optimization_budget"] for row in reference_rows],
        dtype=np.int64,
    )
    for summary in summaries[1:]:
        rows = summary["closed_loop"]["results_by_budget"]
        np.testing.assert_array_equal(
            [row["optimization_budget"] for row in rows],
            budgets,
        )
        for row, reference_row in zip(rows, reference_rows, strict=True):
            for field in (
                "pgd_cost_over_osqp",
                "fista_cost_over_osqp",
                "pgd_mean_closed_loop_cost",
                "fista_mean_closed_loop_cost",
            ):
                np.testing.assert_allclose(
                    row[field],
                    reference_row[field],
                    rtol=0.0,
                    atol=0.0,
                )

    learned_ratios = np.asarray(
        [
            [
                row["learned_cost_over_osqp"]
                for row in summary["closed_loop"]["results_by_budget"]
            ]
            for summary in summaries
        ],
        dtype=np.float64,
    )
    pgd_ratios = np.asarray(
        [row["pgd_cost_over_osqp"] for row in reference_rows],
        dtype=np.float64,
    )
    fista_ratios = np.asarray(
        [row["fista_cost_over_osqp"] for row in reference_rows],
        dtype=np.float64,
    )
    closed_rows = []
    for index, budget in enumerate(budgets):
        values = learned_ratios[:, index]
        mean, std = _mean_and_sample_std(values)
        closed_rows.append(
            {
                "optimization_budget": int(budget),
                "pgd_cost_over_osqp": float(pgd_ratios[index]),
                "fista_cost_over_osqp": float(fista_ratios[index]),
                "learned_cost_over_osqp_by_training_seed": values.tolist(),
                "learned_cost_over_osqp_mean": mean,
                "learned_cost_over_osqp_sample_std": std,
                "learned_cost_over_osqp_min": float(values.min()),
                "learned_cost_over_osqp_max": float(values.max()),
                "fraction_training_seeds_beating_fista": float(
                    np.mean(values < fista_ratios[index])
                ),
                "fraction_training_seeds_beating_pgd": float(
                    np.mean(values < pgd_ratios[index])
                ),
            }
        )

    phase_arrays: dict[str, np.ndarray] = {}
    phase_summary: dict[str, list[dict[str, Any]]] = {}
    for phase in PHASES:
        reference_phase = reference["open_loop_by_phase"][phase]
        learned_phase = np.asarray(
            [
                [
                    row["learned_median_normalized_gap"]
                    for row in summary["open_loop_by_phase"][phase]
                ]
                for summary in summaries
            ],
            dtype=np.float64,
        )
        pgd_phase = np.asarray(
            [row["pgd_median_normalized_gap"] for row in reference_phase],
            dtype=np.float64,
        )
        fista_phase = np.asarray(
            [row["fista_median_normalized_gap"] for row in reference_phase],
            dtype=np.float64,
        )
        rows = []
        for index, budget in enumerate(budgets):
            values = learned_phase[:, index]
            mean, std = _mean_and_sample_std(values)
            rows.append(
                {
                    "optimization_budget": int(budget),
                    "number_of_qps": int(reference_phase[index]["number_of_qps"]),
                    "pgd_median_normalized_gap": float(pgd_phase[index]),
                    "fista_median_normalized_gap": float(fista_phase[index]),
                    "learned_median_normalized_gap_by_training_seed": values.tolist(),
                    "learned_median_normalized_gap_mean": mean,
                    "learned_median_normalized_gap_sample_std": std,
                    "fraction_training_seeds_with_median_better_than_fista": float(
                        np.mean(values < fista_phase[index])
                    ),
                }
            )
        phase_summary[phase] = rows
        phase_arrays[f"{phase}_pgd"] = pgd_phase
        phase_arrays[f"{phase}_fista"] = fista_phase
        phase_arrays[f"{phase}_learned_by_seed"] = learned_phase

    aggregate = {
        "number_of_training_seeds": len(seed_records),
        "model_seeds": [record["model_seed"] for record in seed_records],
        "dataloader_seeds": [
            record["dataloader_seed"] for record in seed_records
        ],
        "dataset_directory": seed_records[0]["dataset_directory"],
        "paired_validation_episodes": True,
        "test_split_used": False,
        "number_of_validation_episodes": reference["closed_loop"][
            "number_of_trials"
        ],
        "closed_loop_results_by_budget": closed_rows,
        "open_loop_results_by_phase": phase_summary,
        "seed_runs": seed_records,
    }
    arrays = {
        "budgets": budgets,
        "closed_loop_pgd_cost_over_osqp": pgd_ratios,
        "closed_loop_fista_cost_over_osqp": fista_ratios,
        "closed_loop_learned_cost_over_osqp_by_seed": learned_ratios,
        **phase_arrays,
    }
    return aggregate, arrays


def plot_seed_aggregate(arrays: dict[str, np.ndarray], *, path: Path) -> None:
    budgets = arrays["budgets"]
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    methods = (
        ("pgd", "PGD", "#1f77b4"),
        ("fista", "FISTA", "#ff7f0e"),
    )
    axis = axes[0, 0]
    for method, label, color in methods:
        axis.semilogy(
            budgets,
            arrays[f"closed_loop_{method}_cost_over_osqp"],
            marker="o",
            color=color,
            label=label,
        )
    learned = arrays["closed_loop_learned_cost_over_osqp_by_seed"]
    axis.semilogy(
        budgets,
        learned.mean(axis=0),
        marker="o",
        color="#2ca02c",
        label="Learned PGD mean",
    )
    axis.fill_between(
        budgets,
        learned.min(axis=0),
        learned.max(axis=0),
        color="#2ca02c",
        alpha=0.18,
        label="Learned seed range",
    )
    zero_indices = np.flatnonzero(budgets == 0)
    if zero_indices.size:
        zero_index = int(zero_indices[0])
        axis.scatter(
            0,
            arrays["closed_loop_pgd_cost_over_osqp"][zero_index],
            marker="x",
            s=55,
            linewidths=1.8,
            color="black",
            zorder=5,
            label="All methods at iteration 0",
        )
    axis.axhline(1.0, color="black", linestyle="--", label="OSQP")
    axis.set_title("Paired closed-loop regulation")
    axis.set_ylabel("Mean cost / OSQP")
    axis.legend(fontsize=8)

    for axis, phase in zip(
        (axes[0, 1], axes[1, 0], axes[1, 1]),
        PHASES,
        strict=True,
    ):
        for method, label, color in methods:
            axis.semilogy(
                budgets,
                arrays[f"{phase}_{method}"],
                marker="o",
                color=color,
                label=label,
            )
        learned_phase = arrays[f"{phase}_learned_by_seed"]
        axis.semilogy(
            budgets,
            learned_phase.mean(axis=0),
            marker="o",
            color="#2ca02c",
            label="Learned PGD mean",
        )
        axis.fill_between(
            budgets,
            learned_phase.min(axis=0),
            learned_phase.max(axis=0),
            color="#2ca02c",
            alpha=0.18,
        )
        if zero_indices.size:
            axis.scatter(
                0,
                arrays[f"{phase}_pgd"][zero_index],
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
    figure.suptitle("Rollout-trained learned PGD across training seeds")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_multiseed(
    *,
    dataset_dir: Path,
    output_root: Path,
    seed_indices: tuple[int, ...],
    epochs: int,
    budgets: tuple[int, ...],
    reuse_existing: bool,
    optimizer_horizon: int = 20,
    train_only: bool = False,
) -> dict[str, Any]:
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if optimizer_horizon <= 0:
        raise ValueError("optimizer_horizon must be positive.")
    for split in ("train", "validation", "test"):
        if not (dataset_dir / f"{split}.pt").exists():
            raise FileNotFoundError(dataset_dir / f"{split}.pt")
    output_root.mkdir(parents=True, exist_ok=True)
    seed_records: list[dict[str, Any]] = []
    for seed_index in seed_indices:
        run_dir = _run_directory(output_root, seed_index)
        config = build_config(
            argparse.Namespace(
                dataset_dir=dataset_dir,
                output_dir=run_dir,
                epochs=epochs,
                optimizer_horizon=optimizer_horizon,
                seed_index=seed_index,
                resume=None,
            )
        )
        checkpoint_path, run_status = _select_or_train(
            config=config,
            reuse_existing=reuse_existing,
        )
        record = {
            "seed_index": seed_index,
            "model_seed": config.seeds.model,
            "dataloader_seed": config.seeds.dataloader,
            "dataset_directory": str(dataset_dir),
            "run_directory": str(run_dir),
            "run_status": run_status,
            "checkpoint": str(checkpoint_path),
            "best_validation_metaloss": float(
                load_checkpoint(
                    checkpoint_path,
                    map_location="cpu",
                )["best_validation_metric"]
            ),
        }
        if not train_only:
            evaluation_dir, evaluation_summary = run_evaluation(
                argparse.Namespace(
                    checkpoint=checkpoint_path,
                    output_dir=run_dir / "validation_rollout_evaluation",
                    evaluation_split="validation",
                    budgets=budgets,
                )
            )
            record["evaluation_directory"] = str(evaluation_dir)
            record["evaluation_summary"] = evaluation_summary
        seed_records.append(record)

    if train_only:
        summary = {
            "train_only": True,
            "optimizer_horizon": optimizer_horizon,
            "epochs": epochs,
            "dataset_directory": str(dataset_dir),
            "test_split_used": False,
            "seed_runs": seed_records,
        }
        summary_path = output_root / "training_summary.json"
        with summary_path.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
            stream.write("\n")
        summary["summary_path"] = str(summary_path)
        return summary

    aggregate, arrays = aggregate_seed_summaries(seed_records)
    aggregate["optimizer_horizon"] = optimizer_horizon
    plot_path = output_root / "multiseed_validation.png"
    raw_path = output_root / "multiseed_validation.npz"
    summary_path = output_root / "multiseed_summary.json"
    plot_seed_aggregate(arrays, path=plot_path)
    np.savez_compressed(raw_path, **arrays)
    aggregate["plot_path"] = str(plot_path)
    aggregate["raw_path"] = str(raw_path)
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(aggregate, stream, indent=2, sort_keys=True)
        stream.write("\n")
    aggregate["summary_path"] = str(summary_path)
    return aggregate


def main() -> None:
    args = parse_args()
    summary = run_multiseed(
        dataset_dir=args.dataset_dir,
        output_root=args.output_root,
        seed_indices=args.seed_indices,
        epochs=args.epochs,
        budgets=args.budgets,
        reuse_existing=args.reuse_existing,
        optimizer_horizon=args.optimizer_horizon,
        train_only=args.train_only,
    )
    if args.train_only:
        print(
            "Rollout-trained quadcopter checkpoints saved\n"
            f"  training horizon: {summary['optimizer_horizon']}\n"
            f"  summary JSON:     {summary['summary_path']}"
        )
        for record in summary["seed_runs"]:
            print(f"  {record['checkpoint']} ({record['run_status']})")
        return
    print(
        "Rollout-trained quadcopter multiseed validation\n"
        f"  model seeds:         {summary['model_seeds']}\n"
        f"  validation episodes: {summary['number_of_validation_episodes']}\n"
        f"  test split used:     {summary['test_split_used']}"
    )
    print("\nBudget | PGD/OSQP | FISTA/OSQP | Learned mean +/- seed std")
    print("-------+----------+------------+-------------------------")
    for row in summary["closed_loop_results_by_budget"]:
        print(
            f"{row['optimization_budget']:6d} | "
            f"{row['pgd_cost_over_osqp']:8.3f} | "
            f"{row['fista_cost_over_osqp']:10.3f} | "
            f"{row['learned_cost_over_osqp_mean']:8.3f} +/- "
            f"{row['learned_cost_over_osqp_sample_std']:.3f}"
        )
    print(
        f"\nAggregate plot: {summary['plot_path']}\n"
        f"Raw values:     {summary['raw_path']}\n"
        f"Summary JSON:   {summary['summary_path']}"
    )


if __name__ == "__main__":
    main()

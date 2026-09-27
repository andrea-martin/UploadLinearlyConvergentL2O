"""Train and evaluate paired medium quadcopter runs across training seeds."""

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

from experiments.mpc.evaluate_closed_loop import parse_budgets
from experiments.mpc.evaluate_quadcopter_learning import run_evaluation
from experiments.mpc.train_quadcopter_cold_start import (
    BASE_MODEL_SEED,
    build_config,
)
from experiments.mpc.train_quadcopter_smoke import run_training
from l2o.training import load_checkpoint


DEFAULT_OUTPUT_ROOT = Path("outputs/mpc_quadcopter/cold_start_medium")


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
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--seed-indices",
        type=parse_seed_indices,
        default=(0, 1, 2),
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument(
        "--budgets",
        type=parse_budgets,
        default=(0, 1, 2, 5, 10, 20, 50, 100, 200),
    )
    parser.add_argument(
        "--reuse-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse complete runs and resume runs with latest.pt (default).",
    )
    return parser.parse_args()


def _run_directory(output_root: Path, seed_index: int) -> Path:
    return output_root / f"seed_{BASE_MODEL_SEED + seed_index}"


def _validate_reusable_checkpoint(
    checkpoint_path: Path,
    expected_config: dict,
) -> None:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    saved = checkpoint["experiment_config"]
    for key in ("task", "model", "training", "seeds"):
        if saved[key] != expected_config[key]:
            raise ValueError(
                f"Existing checkpoint {checkpoint_path} has a different "
                f"{key} configuration and cannot be reused."
            )


def aggregate_seed_evaluations(
    seed_records: list[dict],
) -> tuple[dict, dict[str, np.ndarray]]:
    if not seed_records:
        raise ValueError("At least one seed result is required.")
    loaded = [
        np.load(record["evaluation"]["raw_path"])
        for record in seed_records
    ]
    try:
        budgets = loaded[0]["budgets"]
        for values in loaded[1:]:
            np.testing.assert_array_equal(values["budgets"], budgets)
            for method in ("pgd", "fista"):
                np.testing.assert_allclose(
                    values[f"{method}_normalized_objective_gap"],
                    loaded[0][f"{method}_normalized_objective_gap"],
                    rtol=0.0,
                    atol=0.0,
                )

        baseline_task_gaps = {
            method: loaded[0][f"{method}_normalized_objective_gap"]
            for method in ("pgd", "fista")
        }
        learned_task_gaps = np.stack(
            [
                values["learned_normalized_objective_gap"]
                for values in loaded
            ],
            axis=0,
        )
        baseline_medians = {
            method: np.median(gaps, axis=1)
            for method, gaps in baseline_task_gaps.items()
        }
        learned_seed_medians = np.median(learned_task_gaps, axis=2)

        rows = []
        for budget_index, budget in enumerate(budgets):
            fista_tasks = baseline_task_gaps["fista"][budget_index]
            seed_task_success = np.mean(
                learned_task_gaps[:, budget_index] < fista_tasks[None, :],
                axis=1,
            )
            seed_medians = learned_seed_medians[:, budget_index]
            rows.append(
                {
                    "optimization_budget": int(budget),
                    "pgd_median_normalized_gap": float(
                        baseline_medians["pgd"][budget_index]
                    ),
                    "fista_median_normalized_gap": float(
                        baseline_medians["fista"][budget_index]
                    ),
                    "learned_median_by_training_seed": [
                        float(value) for value in seed_medians
                    ],
                    "learned_median_mean_across_training_seeds": float(
                        seed_medians.mean()
                    ),
                    "learned_median_std_across_training_seeds": float(
                        seed_medians.std(ddof=0)
                    ),
                    "learned_median_min_across_training_seeds": float(
                        seed_medians.min()
                    ),
                    "learned_median_max_across_training_seeds": float(
                        seed_medians.max()
                    ),
                    "learned_fraction_tasks_beating_fista_by_training_seed": [
                        float(value) for value in seed_task_success
                    ],
                    "fraction_training_seeds_with_median_better_than_fista": (
                        float(
                            np.mean(
                                seed_medians
                                < baseline_medians["fista"][budget_index]
                            )
                        )
                    ),
                }
            )
        summary = {
            "number_of_training_seeds": len(seed_records),
            "model_seeds": [
                record["model_seed"] for record in seed_records
            ],
            "validation_task_seed": seed_records[0][
                "validation_task_seed"
            ],
            "paired_validation_tasks": True,
            "test_split_used": False,
            "results_by_budget": rows,
        }
        arrays = {
            "budgets": budgets,
            "pgd_median_normalized_gap": baseline_medians["pgd"],
            "fista_median_normalized_gap": baseline_medians["fista"],
            "learned_median_normalized_gap_by_seed": learned_seed_medians,
        }
        return summary, arrays
    finally:
        for values in loaded:
            values.close()


def plot_seed_aggregate(
    arrays: dict[str, np.ndarray],
    *,
    model_seeds: list[int],
    path: Path,
) -> None:
    budgets = arrays["budgets"]
    learned = arrays["learned_median_normalized_gap_by_seed"]
    epsilon = np.finfo(np.float64).tiny
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    axis.semilogy(
        budgets,
        np.maximum(arrays["pgd_median_normalized_gap"], epsilon),
        marker="o",
        color="#1f77b4",
        label="PGD",
    )
    axis.semilogy(
        budgets,
        np.maximum(arrays["fista_median_normalized_gap"], epsilon),
        marker="o",
        color="#2ca02c",
        label="FISTA",
    )
    for index, (seed, values) in enumerate(
        zip(model_seeds, learned, strict=True)
    ):
        axis.semilogy(
            budgets,
            np.maximum(values, epsilon),
            color="#d62728",
            alpha=0.28,
            linewidth=1.2,
            label=f"Learned seed {seed}" if index == 0 else None,
        )
    learned_mean = learned.mean(axis=0)
    axis.semilogy(
        budgets,
        np.maximum(learned_mean, epsilon),
        marker="o",
        color="#d62728",
        linewidth=2.2,
        label="Learned mean across seeds",
    )
    axis.fill_between(
        budgets,
        np.maximum(learned.min(axis=0), epsilon),
        np.maximum(learned.max(axis=0), epsilon),
        color="#d62728",
        alpha=0.12,
        label="Learned seed range",
    )
    axis.set_xlabel("Optimization iterations")
    axis.set_ylabel("Median normalized objective gap to OSQP")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    axis.set_title("Cold-start validation across training seeds")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_multiseed(
    *,
    output_root: Path,
    seed_indices: tuple[int, ...],
    epochs: int,
    budgets: tuple[int, ...],
    reuse_existing: bool,
) -> dict:
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    output_root.mkdir(parents=True, exist_ok=True)
    seed_records = []
    for seed_index in seed_indices:
        run_dir = _run_directory(output_root, seed_index)
        config = build_config(
            argparse.Namespace(
                output_dir=run_dir,
                epochs=epochs,
                resume=None,
                seed_index=seed_index,
            )
        )
        best_checkpoint = run_dir / "best.pt"
        latest_checkpoint = run_dir / "latest.pt"
        if reuse_existing and best_checkpoint.exists():
            _validate_reusable_checkpoint(
                best_checkpoint,
                config.to_dict(),
            )
            checkpoint_path = best_checkpoint
            run_status = "reused_complete"
        elif reuse_existing and latest_checkpoint.exists():
            checkpoint_path = run_training(
                config,
                resume_from=latest_checkpoint,
            )
            run_status = "resumed"
        else:
            checkpoint_path = run_training(config)
            run_status = "trained"

        evaluation = run_evaluation(
            checkpoint_path=checkpoint_path,
            output_dir=run_dir / "validation_evaluation",
            evaluation_split="validation",
            budgets=budgets,
        )
        seed_records.append(
            {
                "seed_index": seed_index,
                "model_seed": config.seeds.model,
                "training_task_seed": config.seeds.train_tasks,
                "dataloader_seed": config.seeds.dataloader,
                "validation_task_seed": config.seeds.validation_tasks,
                "run_directory": str(run_dir),
                "run_status": run_status,
                "checkpoint": str(checkpoint_path),
                "evaluation": evaluation,
            }
        )

    aggregate, arrays = aggregate_seed_evaluations(seed_records)
    aggregate["seed_runs"] = seed_records
    plot_path = output_root / "multiseed_validation.png"
    plot_seed_aggregate(
        arrays,
        model_seeds=aggregate["model_seeds"],
        path=plot_path,
    )
    raw_path = output_root / "multiseed_validation.npz"
    np.savez_compressed(raw_path, **arrays)
    aggregate["plot_path"] = str(plot_path)
    aggregate["raw_path"] = str(raw_path)
    summary_path = output_root / "multiseed_summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(aggregate, stream, indent=2, sort_keys=True)
        stream.write("\n")
    aggregate["summary_path"] = str(summary_path)
    return aggregate


def main() -> None:
    args = parse_args()
    summary = run_multiseed(
        output_root=args.output_root,
        seed_indices=args.seed_indices,
        epochs=args.epochs,
        budgets=args.budgets,
        reuse_existing=args.reuse_existing,
    )
    print(
        "Quadcopter cold-start multi-seed validation\n"
        f"  model seeds:             {summary['model_seeds']}\n"
        f"  paired validation seed:  {summary['validation_task_seed']}\n"
        f"  test split used:         {summary['test_split_used']}"
    )
    for record in summary["seed_runs"]:
        print(
            f"  seed {record['model_seed']}: "
            f"{record['run_status']}"
        )
    for row in summary["results_by_budget"]:
        if row["optimization_budget"] in {5, 20, 100, 200}:
            print(
                f"\nBudget {row['optimization_budget']}\n"
                f"  FISTA median:         "
                f"{row['fista_median_normalized_gap']:.4e}\n"
                f"  learned seed mean:    "
                f"{row['learned_median_mean_across_training_seeds']:.4e}\n"
                f"  learned seed std:     "
                f"{row['learned_median_std_across_training_seeds']:.4e}"
            )
    print(
        f"\nAggregate plot: {summary['plot_path']}\n"
        f"Raw values:     {summary['raw_path']}\n"
        f"Summary JSON:   {summary['summary_path']}"
    )


if __name__ == "__main__":
    main()

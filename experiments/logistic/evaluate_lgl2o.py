"""Evaluate a faithful deterministic LGL2O guard on logistic-regression tasks."""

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

from experiments.logistic.evaluate_partition_smoke import _oracle_map
from experiments.logistic.train_partition_smoke import load_family, split_indices
from l2o.models import CoordinatewiseLSTMOptimizer
from l2o.rollouts import (
    rollout_logistic_augmented_nag,
    rollout_logistic_learned_optimizer,
    rollout_logistic_lgl2o,
)
from l2o.training import load_checkpoint


THRESHOLDS = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--fallback-step-fraction", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _rollout_batched_gd(batch, *, horizon: int, smoothness: float) -> torch.Tensor:
    current = batch.initial_parameters()
    objectives = [batch.objective(current)]
    step = current.new_tensor(1.0 / smoothness)
    for _ in range(horizon):
        current = current - step * batch.gradient(current)
        objectives.append(batch.objective(current))
    return torch.stack(objectives)


def _first_below(values: np.ndarray, threshold: float) -> int | None:
    indices = np.flatnonzero(values <= threshold)
    return int(indices[0]) if indices.size else None


def _summary(
    gaps: dict[str, np.ndarray],
    learned_selected: np.ndarray,
    *,
    fallback_step_fraction: float,
) -> dict:
    horizon = next(iter(gaps.values())).shape[0] - 1
    budgets = sorted({0, 1, 2, 5, 10, 20, 50, 100, 200, 500} & set(range(horizon + 1)))
    mean_gaps = {name: values.mean(axis=1) for name, values in gaps.items()}
    return {
        "horizon": horizon,
        "number_of_tasks": next(iter(gaps.values())).shape[1],
        "exact_full_objective_guard": True,
        "fallback": "gradient_descent",
        "fallback_step": f"{fallback_step_fraction:g}/L",
        "results_by_budget": [
            {
                "iterations": budget,
                **{
                    f"{name}_mean_normalized_gap": float(values[budget])
                    for name, values in mean_gaps.items()
                },
                "lgl2o_learned_selection_fraction": (
                    None
                    if budget == 0
                    else float(learned_selected[budget - 1].mean())
                ),
            }
            for budget in budgets
        ],
        "iterations_to_mean_normalized_gap": {
            str(threshold): {
                name: _first_below(values, threshold)
                for name, values in mean_gaps.items()
            }
            for threshold in THRESHOLDS
        },
        "guard": {
            "overall_learned_selection_fraction": float(learned_selected.mean()),
            "learned_selections": int(learned_selected.sum()),
            "total_decisions": int(learned_selected.size),
            "fraction_tasks_selecting_learned_by_iteration": learned_selected.mean(
                axis=1
            ).tolist(),
        },
    }


def _plot(
    gaps: dict[str, np.ndarray], learned_selected: np.ndarray, path: Path
) -> None:
    colors = {
        "gd": "#7f7f7f",
        "nag": "#1f77b4",
        "l2o": "#ff7f0e",
        "lgl2o": "#2ca02c",
    }
    labels = {
        "gd": "GD fallback",
        "nag": "NAG reference",
        "l2o": "Unguarded L2O",
        "lgl2o": "LGL2O",
    }
    figure, (gap_axis, guard_axis) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for name, values in gaps.items():
        clipped = np.maximum(values, 1e-14)
        iterations = np.arange(clipped.shape[0])
        gap_axis.semilogy(
            iterations,
            clipped.mean(axis=1),
            color=colors[name],
            linewidth=2.0,
            label=labels[name],
        )
        gap_axis.fill_between(
            iterations,
            np.quantile(clipped, 0.1, axis=1),
            np.quantile(clipped, 0.9, axis=1),
            color=colors[name],
            alpha=0.10,
        )
    guard_axis.plot(
        np.arange(1, learned_selected.shape[0] + 1),
        learned_selected.mean(axis=1),
        color=colors["lgl2o"],
        linewidth=1.8,
    )
    gap_axis.set_xlabel("Optimization iteration")
    gap_axis.set_ylabel("Mean normalized objective gap")
    gap_axis.legend(fontsize=8)
    gap_axis.grid(True, which="both", alpha=0.25)
    guard_axis.set_xlabel("Optimization iteration")
    guard_axis.set_ylabel("Fraction of tasks selecting L2O")
    guard_axis.set_ylim(-0.03, 1.03)
    guard_axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict:
    if min(args.horizon, args.threads) <= 0:
        raise ValueError("horizon and threads must be positive.")
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    if config.get("method") != "unguarded_coordinatewise_l2o":
        raise ValueError("Checkpoint is not a coordinatewise LGL2O base model.")
    benchmark_dir = args.benchmark_dir or Path(config["benchmark_dir"])
    data_dir = args.data_dir or Path(config["data_dir"])
    output_dir = args.output_dir or args.checkpoint.parent / f"{args.split}_lgl2o"
    with (benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    family = load_family(data_dir=data_dir, benchmark_summary=benchmark)
    indices = split_indices(benchmark, args.split)
    batch = family.batch(indices)
    model_config = config["model"]
    model = CoordinatewiseLSTMOptimizer(
        hidden_size=int(model_config["hidden_size"]),
        preprocessing_scale=float(model_config["preprocessing_scale"]),
    ).double()
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    smoothness = float(benchmark["spectral_constants"]["smoothness"])

    def learned_proposal(current, objective, gradient, state, iteration):
        del objective, iteration
        if state is None:
            state = model.initial_state(
                batch.batch_size, batch.dimension, reference=current
            )
        update, next_state = model(gradient, state)
        return current + update, next_state

    with torch.inference_mode():
        gd_objective = _rollout_batched_gd(
            batch, horizon=args.horizon, smoothness=smoothness
        )
        nag = rollout_logistic_augmented_nag(
            batch, horizon=args.horizon, smoothness=smoothness
        )
        raw = rollout_logistic_learned_optimizer(
            batch, horizon=args.horizon, model=model
        )
        guarded = rollout_logistic_lgl2o(
            batch,
            horizon=args.horizon,
            smoothness=smoothness,
            learned_proposal=learned_proposal,
            fallback_step_fraction=args.fallback_step_fraction,
        )
    if not torch.all(
        guarded.objective_history[1:]
        <= guarded.fallback_objective_history + 1e-12
    ):
        raise RuntimeError("LGL2O accepted a point worse than its fallback.")

    oracle = _oracle_map(benchmark_dir / "oracles.pt")
    optimum = np.asarray([oracle[index] for index in indices], dtype=np.float64)
    objective_arrays = {
        "gd": gd_objective.numpy(),
        "nag": nag.objective_history.numpy(),
        "l2o": raw.objective_history.numpy(),
        "lgl2o": guarded.objective_history.numpy(),
    }
    initial_gap = objective_arrays["gd"][0] - optimum
    gaps = {
        name: np.maximum(values - optimum, 0.0) / initial_gap
        for name, values in objective_arrays.items()
    }
    selections = guarded.learned_selected_history.numpy()
    summary = _summary(
        gaps,
        selections,
        fallback_step_fraction=args.fallback_step_fraction,
    )
    summary.update(
        {
            "split": args.split,
            "test_split_used": args.split == "test",
            "checkpoint": str(args.checkpoint),
            "fallback_step_fraction": args.fallback_step_fraction,
            "paper_fidelity": {
                "algorithm": "deterministic LGL2O Algorithm 1",
                "guard_loss": "exact full-batch objective",
                "base_l2o": "two-layer coordinatewise LSTM with 20-cell default",
                "gradient_preprocessing": "Andrychowicz et al. (2016)",
                "fallback": "full-batch gradient descent",
            },
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    np.savez_compressed(
        output_dir / "trajectories.npz",
        task_indices=np.asarray(indices),
        optimal_objective=optimum,
        gd_normalized_gap=gaps["gd"],
        nag_normalized_gap=gaps["nag"],
        l2o_normalized_gap=gaps["l2o"],
        lgl2o_normalized_gap=gaps["lgl2o"],
        lgl2o_learned_selected=selections,
        lgl2o_learned_candidate_objective=(
            guarded.learned_candidate_objective_history.numpy()
        ),
        lgl2o_fallback_objective=guarded.fallback_objective_history.numpy(),
    )
    _plot(gaps, selections, output_dir / "lgl2o_comparison.png")
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {output_dir}")
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

"""Compare decay-envelope learned NAG with the same nondecaying LSTM plus LGL2O."""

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

from experiments.logistic.evaluate_lgl2o import _rollout_batched_gd
from experiments.logistic.evaluate_partition_smoke import _oracle_map
from experiments.logistic.train_partition_smoke import load_family, split_indices
from l2o.models import (
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    RecurrentAugmentation,
    build_optimizer_features,
)
from l2o.rollouts import rollout_logistic_augmented_nag, rollout_logistic_lgl2o
from l2o.training import load_checkpoint


THRESHOLDS = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decaying-checkpoint", type=Path, default=None)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _first_below(values: np.ndarray, threshold: float) -> int | None:
    indices = np.flatnonzero(values <= threshold)
    return int(indices[0]) if indices.size else None


def _first_worse(left: np.ndarray, right: np.ndarray) -> int | None:
    indices = np.flatnonzero(left.mean(axis=1) > right.mean(axis=1))
    return int(indices[0]) if indices.size else None


def _feature_preprocessing(
    model_config: dict,
) -> tuple[bool, OptimizerFeatureScales | None, dict]:
    """Recover the feature transform stored in a learned-optimizer checkpoint."""

    normalization = model_config.get(
        "feature_normalization", {"mode": "legacy_per_task_infinity"}
    )
    mode = normalization.get("mode")
    if mode == "fixed_training_nag_quantile":
        scales = OptimizerFeatureScales.from_dict(normalization["scales"])
        return False, scales, {
            "mode": mode,
            "scales": scales.to_dict(),
        }
    if mode == "legacy_per_task_infinity":
        return bool(model_config.get("normalize_features", True)), None, {
            "mode": mode
        }
    raise ValueError(f"Unsupported feature-normalization mode: {mode!r}.")


def _plot(
    gaps: dict[str, np.ndarray], selections: np.ndarray, path: Path
) -> None:
    styles = {
        "gd": ("GD fallback", "#7f7f7f"),
        "nag": ("NAG", "#1f77b4"),
        "decaying": ("ExpL2O (ours)", "#9467bd"),
        "unguarded": ("NoConvL2O", "#ff7f0e"),
        "guarded": ("LGL2O (same LSTM)", "#2ca02c"),
    }
    figure, (gap_axis, guard_axis) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for name, values in gaps.items():
        label, color = styles[name]
        clipped = np.maximum(values, 1e-14)
        iterations = np.arange(clipped.shape[0])
        gap_axis.semilogy(
            iterations,
            clipped.mean(axis=1),
            label=label,
            color=color,
            linewidth=2,
        )
        gap_axis.fill_between(
            iterations,
            np.quantile(clipped, 0.1, axis=1),
            np.quantile(clipped, 0.9, axis=1),
            color=color,
            alpha=0.1,
        )
    guard_axis.plot(
        np.arange(1, selections.shape[0] + 1),
        selections.mean(axis=1),
        color="#2ca02c",
        linewidth=1.8,
    )
    gap_axis.set_xlabel("Optimization iteration")
    gap_axis.set_ylabel("Mean normalized objective gap")
    gap_axis.grid(True, which="both", alpha=0.25)
    gap_axis.legend(fontsize=8)
    guard_axis.set_xlabel("Optimization iteration")
    guard_axis.set_ylabel("Fraction of tasks selecting learned NAG")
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
    model_config = config["model"]
    if model_config.get("envelope_mode") != "constant":
        raise ValueError("Checkpoint must use the constant nondecaying magnitude.")
    normalize_features, feature_scales, feature_normalization = (
        _feature_preprocessing(model_config)
    )
    benchmark_dir = args.benchmark_dir or Path(config["benchmark_dir"])
    data_dir = args.data_dir or Path(config["data_dir"])
    output_dir = args.output_dir or args.checkpoint.parent / f"{args.split}_lgl2o"
    with (benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    family = load_family(data_dir=data_dir, benchmark_summary=benchmark)
    indices = split_indices(benchmark, args.split)
    batch = family.batch(indices)
    model = ConstantRecurrentAugmentation(
        input_size=2 * batch.dimension + 1,
        hidden_size=int(model_config["hidden_size"]),
        output_size=batch.dimension,
        initial_magnitude=float(model_config["initial_coefficients"][0]),
        learn_initial_state=bool(model_config["learn_initial_state"]),
    ).double()
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()
    decaying_model = None
    decaying_feature_scales = None
    decaying_normalize_features = normalize_features
    if args.decaying_checkpoint is not None:
        decaying_checkpoint = load_checkpoint(
            args.decaying_checkpoint, map_location="cpu"
        )
        decaying_config = decaying_checkpoint["experiment_config"]
        decaying_model_config = decaying_config["model"]
        if decaying_model_config.get("envelope_mode", "exponential") != "exponential":
            raise ValueError("decaying-checkpoint must use exponential decay.")
        if (
            int(decaying_model_config["hidden_size"])
            != int(model_config["hidden_size"])
        ):
            raise ValueError("Constant and decaying models must share hidden size.")
        (
            decaying_normalize_features,
            decaying_feature_scales,
            decaying_feature_normalization,
        ) = _feature_preprocessing(decaying_model_config)
        if decaying_feature_normalization != feature_normalization:
            raise ValueError(
                "Constant and decaying models must use identical feature "
                "normalization and fixed scales."
            )
        decaying_model = RecurrentAugmentation(
            input_size=2 * batch.dimension + 1,
            hidden_size=int(decaying_model_config["hidden_size"]),
            output_size=batch.dimension,
            polynomial_degree=int(decaying_model_config["polynomial_degree"]),
            gamma=float(decaying_model_config["gamma"]),
            initial_coefficients=tuple(decaying_model_config["initial_coefficients"]),
            learn_initial_state=bool(decaying_model_config["learn_initial_state"]),
        ).double()
        load_checkpoint(
            args.decaying_checkpoint, model=decaying_model, map_location="cpu"
        )
        decaying_model.eval()
    smoothness = float(benchmark["spectral_constants"]["smoothness"])
    step = batch.features.new_tensor(1.0 / smoothness)
    root_l = batch.features.new_tensor(smoothness).sqrt()
    root_mu = batch.features.new_tensor(batch.l2_regularization).sqrt()
    momentum = (root_l - root_mu) / (root_l + root_mu)

    def learned_nag_proposal(current, objective, gradient, state, iteration):
        if state is None:
            previous = current.clone()
            recurrent_state = model.initial_state(
                batch.batch_size, reference=current
            )
        else:
            previous, recurrent_state = state
        extrapolated = current + momentum * (current - previous)
        if iteration == 0:
            objective_at_extrapolated = objective
            gradient_at_extrapolated = gradient
        else:
            objective_at_extrapolated, gradient_at_extrapolated = (
                batch.objective_and_gradient(extrapolated)
            )
        baseline_next = extrapolated - step * gradient_at_extrapolated
        features = build_optimizer_features(
            extrapolated,
            objective_at_extrapolated,
            gradient_at_extrapolated,
            normalize=normalize_features,
            feature_scales=feature_scales,
        )
        flat_update, next_recurrent_state = model(
            features, recurrent_state, iteration
        )
        candidate = baseline_next + flat_update.unsqueeze(-1)
        return candidate, (current, next_recurrent_state)

    with torch.inference_mode():
        gd_objective = _rollout_batched_gd(
            batch, horizon=args.horizon, smoothness=smoothness
        )
        nag = rollout_logistic_augmented_nag(
            batch, horizon=args.horizon, smoothness=smoothness
        )
        decaying = (
            rollout_logistic_augmented_nag(
                batch,
                horizon=args.horizon,
                smoothness=smoothness,
                model=decaying_model,
                normalize_features=decaying_normalize_features,
                feature_scales=decaying_feature_scales,
            )
            if decaying_model is not None
            else None
        )
        unguarded = rollout_logistic_augmented_nag(
            batch,
            horizon=args.horizon,
            smoothness=smoothness,
            model=model,
            normalize_features=normalize_features,
            feature_scales=feature_scales,
        )
        guarded = rollout_logistic_lgl2o(
            batch,
            horizon=args.horizon,
            smoothness=smoothness,
            learned_proposal=learned_nag_proposal,
            fallback_step_fraction=1.0,
        )
    if not torch.all(
        guarded.objective_history[1:]
        <= guarded.fallback_objective_history + 1e-12
    ):
        raise RuntimeError("LGL2O accepted a point worse than its GD fallback.")

    oracle = _oracle_map(benchmark_dir / "oracles.pt")
    optimum = np.asarray([oracle[index] for index in indices], dtype=np.float64)
    objectives = {
        "gd": gd_objective.numpy(),
        "nag": nag.objective_history.numpy(),
        "unguarded": unguarded.objective_history.numpy(),
        "guarded": guarded.objective_history.numpy(),
    }
    if decaying is not None:
        objectives["decaying"] = decaying.objective_history.numpy()
    initial_gap = objectives["gd"][0] - optimum
    gaps = {
        name: np.maximum(values - optimum, 0.0) / initial_gap
        for name, values in objectives.items()
    }
    selections = guarded.learned_selected_history.numpy()
    means = {name: values.mean(axis=1) for name, values in gaps.items()}
    budgets = sorted(
        {0, 1, 2, 5, 10, 20, 50, 100, 200, 500}
        & set(range(args.horizon + 1))
    )
    summary = {
        "split": args.split,
        "test_split_used": args.split == "test",
        "checkpoint": str(args.checkpoint),
        "decaying_checkpoint": (
            str(args.decaying_checkpoint)
            if args.decaying_checkpoint is not None
            else None
        ),
        "horizon": args.horizon,
        "number_of_tasks": len(indices),
        "comparison": "same_lstm_decay_envelope_versus_exact_loss_guard",
        "feature_normalization": feature_normalization,
        "nondecaying_update": "c * tanh(direction), with learned positive c",
        "guard": {
            "algorithm": "deterministic LGL2O Algorithm 1",
            "fallback": "gradient descent with step 1/L",
            "exact_full_objective": True,
            "overall_learned_selection_fraction": float(selections.mean()),
            "learned_selections": int(selections.sum()),
            "total_decisions": int(selections.size),
            "fraction_tasks_selecting_learned_by_iteration": selections.mean(
                axis=1
            ).tolist(),
        },
        "results_by_budget": [
            {
                "iterations": budget,
                **{
                    f"{name}_mean_normalized_gap": float(values[budget])
                    for name, values in means.items()
                },
                "guarded_learned_selection_fraction": (
                    None if budget == 0 else float(selections[budget - 1].mean())
                ),
            }
            for budget in budgets
        ],
        "iterations_to_mean_normalized_gap": {
            str(threshold): {
                name: _first_below(values, threshold)
                for name, values in means.items()
            }
            for threshold in THRESHOLDS
        },
        "first_iteration_unguarded_mean_worse_than_nag": _first_worse(
            gaps["unguarded"], gaps["nag"]
        ),
        "first_iteration_guarded_mean_worse_than_nag": _first_worse(
            gaps["guarded"], gaps["nag"]
        ),
    }
    if "decaying" in gaps:
        summary["first_iteration_guarded_mean_worse_than_decaying"] = _first_worse(
            gaps["guarded"], gaps["decaying"]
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
        unguarded_normalized_gap=gaps["unguarded"],
        guarded_normalized_gap=gaps["guarded"],
        guarded_learned_selected=selections,
        guarded_learned_candidate_objective=(
            guarded.learned_candidate_objective_history.numpy()
        ),
        guarded_fallback_objective=guarded.fallback_objective_history.numpy(),
        **(
            {"decaying_normalized_gap": gaps["decaying"]}
            if "decaying" in gaps
            else {}
        ),
    )
    _plot(gaps, selections, output_dir / "same_lstm_lgl2o_comparison.png")
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {output_dir}")
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

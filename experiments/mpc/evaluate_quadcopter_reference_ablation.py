"""Diagnose which reference changes break the learned MPC optimizer."""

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
    DEFAULT_CHECKPOINT,
    _build_model,
    evaluate_paired_controllers,
    parse_budgets,
    summarize_results,
)
from l2o.reproducibility import make_generator, seed_everything
from l2o.tasks import (
    build_quadcopter_mpc_benchmark,
    generate_quadcopter_mpc_batch,
    generate_quadcopter_reference_ablation,
)
from l2o.training import load_checkpoint


REFERENCE_MODES = (
    "constant_yaw",
    "constant_pose",
    "smooth_yaw",
    "smooth_pose",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--budgets", type=parse_budgets, default=(5, 10, 20))
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--control-horizon", type=int, default=30)
    parser.add_argument(
        "--transition-steps",
        type=int,
        default=11,
        help="Reference samples in the smooth transition, including both endpoints.",
    )
    parser.add_argument("--target-seed", type=int, default=76_301)
    parser.add_argument("--position-half-width", type=float, default=0.25)
    parser.add_argument("--vertical-half-width", type=float, default=0.20)
    parser.add_argument("--yaw-half-width", type=float, default=0.15)
    parser.add_argument("--disturbance-scale", type=float, default=1.0)
    parser.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def plot_cost_ratio_ablation(
    *,
    budgets: np.ndarray,
    mode_arrays: dict[str, dict[str, np.ndarray]],
    mode_osqp: dict[str, dict[str, np.ndarray]],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, sharey=True)
    labels = {
        "constant_yaw": "Constant yaw",
        "constant_pose": "Constant pose",
        "smooth_yaw": "Smooth yaw transition",
        "smooth_pose": "Smooth pose transition",
    }
    for axis, mode in zip(axes.flat, REFERENCE_MODES, strict=True):
        osqp_mean = mode_osqp[mode]["cost"].mean()
        for method, label, color in (
            ("pgd", "PGD", "#1f77b4"),
            ("fista", "FISTA", "#ff7f0e"),
            ("learned", "Learned PGD", "#2ca02c"),
        ):
            ratio = (
                mode_arrays[mode][f"{method}_cost"].mean(axis=1)
                / osqp_mean
            )
            axis.semilogy(
                budgets,
                ratio,
                marker="o",
                color=color,
                label=label,
            )
        axis.axhline(1.0, color="black", linestyle="--", label="OSQP")
        axis.set_title(labels[mode])
        axis.set_xlabel("Iterations per MPC step")
        axis.set_ylabel("Mean closed-loop cost / OSQP")
        axis.grid(True, which="both", alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle("Reference-distribution ablation with paired trials")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_reference_modes(
    *,
    references: dict[str, torch.Tensor],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), sharex=True)
    state_indices = (2, 3, 4, 5)
    state_labels = ("yaw", "x", "y", "z")
    colors = {
        "constant_yaw": "#1f77b4",
        "constant_pose": "#ff7f0e",
        "smooth_yaw": "#2ca02c",
        "smooth_pose": "#9467bd",
    }
    labels = {
        "constant_yaw": "Constant yaw",
        "constant_pose": "Constant pose",
        "smooth_yaw": "Smooth yaw",
        "smooth_pose": "Smooth pose",
    }
    for axis, state_index, state_label in zip(
        axes.flat,
        state_indices,
        state_labels,
        strict=True,
    ):
        for mode in REFERENCE_MODES:
            axis.plot(
                references[mode][0, :, state_index, 0].cpu().numpy(),
                color=colors[mode],
                label=labels[mode],
            )
        axis.set_ylabel(f"{state_label} reference")
        axis.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel("Reference sample")
    axes[1, 1].set_xlabel("Reference sample")
    axes[0, 0].legend(ncol=2)
    figure.suptitle("Paired reference modes for representative trial")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_stage_cost_over_time(
    *,
    mode_arrays: dict[str, dict[str, np.ndarray]],
    mode_osqp: dict[str, dict[str, np.ndarray]],
    maximum_budget_index: int,
    maximum_budget: int,
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, sharey=True)
    labels = {
        "constant_yaw": "Constant yaw",
        "constant_pose": "Constant pose",
        "smooth_yaw": "Smooth yaw transition",
        "smooth_pose": "Smooth pose transition",
    }
    for axis, mode in zip(axes.flat, REFERENCE_MODES, strict=True):
        for method, label, color in (
            ("pgd", "PGD", "#1f77b4"),
            ("fista", "FISTA", "#ff7f0e"),
            ("learned", "Learned PGD", "#2ca02c"),
        ):
            mean_stage_cost = mode_arrays[mode][
                f"{method}_stage_cost"
            ][maximum_budget_index].mean(axis=1)
            axis.semilogy(
                np.maximum(mean_stage_cost, np.finfo(np.float64).tiny),
                color=color,
                label=label,
            )
        axis.semilogy(
            np.maximum(
                mode_osqp[mode]["stage_cost"].mean(axis=1),
                np.finfo(np.float64).tiny,
            ),
            color="black",
            linestyle="--",
            label="OSQP",
        )
        axis.set_title(labels[mode])
        axis.set_xlabel("Control step")
        axis.set_ylabel("Mean stage cost")
        axis.grid(True, which="both", alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle(
        f"Closed-loop error accumulation at {maximum_budget} iterations"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_ablation(args: argparse.Namespace) -> tuple[Path, dict]:
    if args.trials <= 0 or args.control_horizon <= 0:
        raise ValueError("trials and control_horizon must be positive.")
    if args.disturbance_scale < 0:
        raise ValueError("disturbance_scale must be nonnegative.")
    if args.position_half_width < 0 or args.vertical_half_width < 0:
        raise ValueError("Position half widths must be nonnegative.")
    if args.yaw_half_width < 0:
        raise ValueError("yaw_half_width must be nonnegative.")

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["experiment_config"]
    task = config["task"]
    training = config["training"]
    seeds = config["seeds"]
    dtype = torch.float64 if training["dtype"] == "float64" else torch.float32
    seed_everything(
        int(seeds["model"]),
        deterministic_algorithms=bool(training["deterministic_algorithms"]),
    )
    benchmark = build_quadcopter_mpc_benchmark(
        horizon=int(task["prediction_horizon"]),
        dtype=dtype,
    )
    initial_batch = generate_quadcopter_mpc_batch(
        benchmark,
        batch_size=args.trials,
        spread=float(task["test_spread"]),
        generator=make_generator(int(seeds["test_tasks"])),
    )
    number_of_reference_steps = (
        args.control_horizon + benchmark.problem.horizon
    )
    references = generate_quadcopter_reference_ablation(
        benchmark.problem,
        initial_state=initial_batch.initial_state,
        number_of_steps=number_of_reference_steps,
        transition_steps=args.transition_steps,
        generator=make_generator(args.target_seed),
        position_half_width=(
            args.position_half_width,
            args.position_half_width,
            args.vertical_half_width,
        ),
        yaw_half_width=args.yaw_half_width,
    )
    disturbance_std = torch.tensor(
        [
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
        ],
        dtype=dtype,
    )
    disturbances = (
        args.disturbance_scale
        * disturbance_std[None, None, :, None]
        * torch.randn(
            args.trials,
            args.control_horizon,
            benchmark.problem.state_dimension,
            1,
            dtype=dtype,
            generator=make_generator(int(seeds["process_noise"])),
        )
    )
    model = _build_model(checkpoint, benchmark.problem.control_dimension)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    model.eval()

    mode_arrays: dict[str, dict[str, np.ndarray]] = {}
    mode_osqp: dict[str, dict[str, np.ndarray]] = {}
    mode_summaries = {}
    budgets = np.asarray(args.budgets, dtype=np.int64)
    for mode in REFERENCE_MODES:
        arrays, osqp_arrays = evaluate_paired_controllers(
            problem=benchmark.problem,
            initial_state=initial_batch.initial_state,
            disturbances=disturbances,
            reference_trajectory=references[mode],
            model=model,
            budgets=args.budgets,
            normalize_features=bool(config["model"]["normalize_features"]),
            warm_start=args.warm_start,
        )
        mode_arrays[mode] = arrays
        mode_osqp[mode] = osqp_arrays
        mode_summaries[mode] = summarize_results(
            budgets=budgets,
            arrays=arrays,
            osqp_arrays=osqp_arrays,
        )

    summary = {
        "ablation_design": {
            "constant_vs_smooth": True,
            "yaw_only_vs_pose": True,
            "paired_terminal_targets": True,
            "paired_initial_states_and_disturbances": True,
        },
        "number_of_trials": args.trials,
        "prediction_horizon": benchmark.problem.horizon,
        "control_horizon": args.control_horizon,
        "transition_steps": args.transition_steps,
        "target_seed": args.target_seed,
        "process_noise_seed": int(seeds["process_noise"]),
        "disturbance_scale": args.disturbance_scale,
        "warm_start": bool(args.warm_start),
        "results_by_reference_mode": mode_summaries,
    }
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.checkpoint.parent / "reference_ablation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_arrays: dict[str, np.ndarray] = {
        "budgets": budgets,
        "initial_state": initial_batch.initial_state.cpu().numpy(),
        "disturbances": disturbances.cpu().numpy(),
    }
    for mode in REFERENCE_MODES:
        raw_arrays[f"{mode}_reference"] = references[mode].cpu().numpy()
        raw_arrays.update(
            {
                f"{mode}_{name}": value
                for name, value in mode_arrays[mode].items()
            }
        )
        raw_arrays.update(
            {
                f"{mode}_osqp_{name}": value
                for name, value in mode_osqp[mode].items()
            }
        )
    np.savez_compressed(
        output_dir / "reference_ablation.npz",
        **raw_arrays,
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    plot_cost_ratio_ablation(
        budgets=budgets,
        mode_arrays=mode_arrays,
        mode_osqp=mode_osqp,
        path=output_dir / "cost_ratio_ablation.png",
    )
    plot_reference_modes(
        references=references,
        path=output_dir / "reference_modes.png",
    )
    plot_stage_cost_over_time(
        mode_arrays=mode_arrays,
        mode_osqp=mode_osqp,
        maximum_budget_index=len(args.budgets) - 1,
        maximum_budget=args.budgets[-1],
        path=output_dir / "stage_cost_over_time.png",
    )
    return output_dir, summary


def main() -> None:
    args = parse_args()
    output_dir, summary = run_ablation(args)
    print(
        "Reference mode | Budget | PGD/OSQP | FISTA/OSQP | "
        "Learned/OSQP"
    )
    print("---------------+--------+----------+------------+-------------")
    for mode in REFERENCE_MODES:
        rows = summary["results_by_reference_mode"][mode]["results_by_budget"]
        for row in rows:
            print(
                f"{mode:14s} | "
                f"{row['optimization_budget']:6d} | "
                f"{row['pgd_cost_over_osqp']:8.3f} | "
                f"{row['fista_cost_over_osqp']:10.3f} | "
                f"{row['learned_cost_over_osqp']:11.3f}"
            )
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

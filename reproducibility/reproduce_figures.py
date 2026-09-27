"""Regenerate the manuscript MNIST and MPC figures from frozen raw results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

_cache = Path(tempfile.gettempdir()) / "l2o-reproduction-matplotlib-cache"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MultipleLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT_DIR = ROOT / "generated_figures"
MNIST_SEEDS = (93001, 93011, 93021)
MPC_METHODS = ("pgd", "ours", "augl2o", "lgl2o")
STYLES = {
    "gd": ("GD", "#1f77b4"),
    "nag": ("NAG", "#ff7f0e"),
    "decaying": ("ExpL2O (ours)", "#2ca02c"),
    "unguarded": ("NoConvL2O", "#d62728"),
    "guarded": ("LGL2O", "#9467bd"),
    "pgd": ("PGD", "#1f77b4"),
    "ours": ("ExpL2O (ours)", "#2ca02c"),
    "augl2o": ("NoConvL2O", "#d62728"),
    "lgl2o": ("LGL2O", "#9467bd"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--usetex",
        action="store_true",
        help="Use a local LaTeX installation for manuscript-matching typography.",
    )
    return parser.parse_args()


def _style(*, usetex: bool) -> None:
    plt.rcParams.update(
        {
            "text.usetex": usetex,
            "text.latex.preamble": r"\usepackage{amsmath}" if usetex else "",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)


def _load_mnist(data_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    per_seed = []
    for seed in MNIST_SEEDS:
        path = data_dir / "mnist" / "test" / f"trajectories_seed_{seed}.npz"
        with np.load(path) as payload:
            per_seed.append({key: payload[key].copy() for key in payload.files})
    reference_tasks = per_seed[0]["task_indices"]
    for payload in per_seed[1:]:
        np.testing.assert_array_equal(payload["task_indices"], reference_tasks)
    methods = ("gd", "nag", "decaying", "unguarded", "guarded")
    curves = {
        method: np.stack(
            [payload[f"{method}_normalized_gap"].mean(axis=1) for payload in per_seed]
        )
        for method in methods
    }
    selections = np.stack(
        [payload["guarded_learned_selected"].mean(axis=1) for payload in per_seed]
    )
    return curves, selections


def _plot_mnist_gap(curves: dict[str, np.ndarray], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.25, 3.05), layout="constrained")
    horizon = next(iter(curves.values())).shape[1] - 1
    iterations = np.arange(horizon + 1)
    positive = np.concatenate([value[value > 0] for value in curves.values()])
    lower_exponent = int(np.floor(np.log10(positive.min())))
    floor = 10.0**lower_exponent
    for method, values in curves.items():
        label, color = STYLES[method]
        mean = values.mean(axis=0)
        axis.semilogy(iterations, np.maximum(mean, floor), color=color, label=label,
                      linewidth=1.8, zorder=3 if method not in {"gd", "nag"} else 2)
        if method not in {"gd", "nag"}:
            axis.fill_between(
                iterations,
                np.maximum(values.min(axis=0), floor),
                np.maximum(values.max(axis=0), floor),
                color=color,
                alpha=0.11,
                linewidth=0,
                zorder=1,
            )
    axis.axvline(160, color="black", linestyle="--", linewidth=1.0, zorder=2)

    inset_horizon = 40
    inset = axis.inset_axes([0.075, 0.10, 0.36, 0.30])
    inset_iterations = iterations[: inset_horizon + 1]
    inset_positive = []
    for method, values in curves.items():
        _, color = STYLES[method]
        mean = values.mean(axis=0)[: inset_horizon + 1]
        inset_positive.append(mean[mean > 0])
        inset.semilogy(inset_iterations, np.maximum(mean, floor), color=color,
                       linewidth=1.15)
        if method not in {"gd", "nag"}:
            inset.fill_between(
                inset_iterations,
                np.maximum(values.min(axis=0)[: inset_horizon + 1], floor),
                np.maximum(values.max(axis=0)[: inset_horizon + 1], floor),
                color=color,
                alpha=0.09,
                linewidth=0,
            )
    inset.set_xlim(0, inset_horizon)
    inset.set_ylim(max(floor, 0.8 * min(v.min() for v in inset_positive)), 1.15)
    inset.set_xticks([0, 20, 40])
    inset.tick_params(axis="both", which="major", labelsize=6.5, length=2.5)
    inset.tick_params(axis="both", which="minor", length=1.5)
    inset.grid(True, which="major", color="0.85", linewidth=0.4)

    exponents = list(range(0, lower_exponent - 1, -2))
    if exponents[-1] != lower_exponent:
        exponents.append(lower_exponent)
    axis.yaxis.set_major_locator(FixedLocator([10.0**value for value in exponents]))
    axis.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    axis.xaxis.set_major_locator(MultipleLocator(100))
    axis.xaxis.set_minor_locator(MultipleLocator(50))
    axis.set_xlabel("Iteration count")
    axis.set_ylabel("Mean normalized objective gap")
    axis.set_xlim(0, horizon)
    axis.set_ylim(floor, 1.35)
    axis.grid(True, which="major", color="0.82", linewidth=0.55)
    axis.grid(True, which="minor", axis="x", color="0.91", linewidth=0.4)
    axis.legend(loc="upper right", frameon=True, framealpha=0.96, edgecolor="0.8")
    _save(figure, output_dir / "mnist_objective_gap")


def _plot_mnist_guard(selections: np.ndarray, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.25, 2.50), layout="constrained")
    iterations = np.arange(1, selections.shape[1] + 1)
    _, color = STYLES["guarded"]
    axis.fill_between(iterations, selections.min(axis=0), selections.max(axis=0),
                      color=color, alpha=0.16, linewidth=0)
    axis.plot(iterations, selections.mean(axis=0), color=color, linewidth=1.8)
    axis.axvline(160, color="black", linestyle="--", linewidth=1.0, zorder=2)
    axis.axhline(0.5, color="0.65", linestyle=":", linewidth=0.8, zorder=0)
    axis.xaxis.set_major_locator(MultipleLocator(100))
    axis.xaxis.set_minor_locator(MultipleLocator(50))
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.set_xlabel("Iteration count")
    axis.set_ylabel("Fraction of accepted learned steps")
    axis.set_xlim(0, selections.shape[1])
    axis.set_ylim(-0.02, 1.02)
    axis.grid(True, which="major", color="0.84", linewidth=0.55)
    axis.grid(True, which="minor", axis="x", color="0.92", linewidth=0.4)
    _save(figure, output_dir / "mnist_guard_acceptance")


def _validation_losses(path: Path, epochs: int) -> np.ndarray:
    losses = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["split"] == "validation":
                losses.append(float(record["metrics"]["meta_loss"]))
    if len(losses) != epochs:
        raise ValueError(f"Expected {epochs} validation records in {path}.")
    return np.asarray(losses)


def _plot_mnist_training(data_dir: Path, output_dir: Path) -> None:
    stages = (("stage1", 20, r"Stage 1: horizon $100$"),
              ("stage2", 5, r"Stage 2: horizon $160$ (iterations $100$--$160$)"))
    methods = (("exp", "ExpL2O (ours)", "#2ca02c"),
               ("noconv", "NoConvL2O", "#d62728"))
    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.55), layout="constrained")
    for axis, (stage, epochs, title) in zip(axes, stages, strict=True):
        x = np.arange(1, epochs + 1)
        for method, label, color in methods:
            values = np.stack([
                _validation_losses(
                    data_dir / "mnist" / "training_logs" / f"{method}_{stage}"
                    / f"metrics_seed_{seed}.jsonl",
                    epochs,
                )
                for seed in MNIST_SEEDS
            ])
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1)
            axis.plot(x, mean, color=color, marker="o", markersize=3,
                      linewidth=1.8, label=label)
            axis.fill_between(x, np.maximum(mean - std, np.finfo(float).tiny),
                              mean + std, color=color, alpha=0.14, linewidth=0)
        axis.set_yscale("log")
        axis.set_xlim(1, epochs)
        axis.set_xlabel("Epoch")
        axis.set_title(title)
        axis.grid(True, which="major", color="0.84", linewidth=0.55)
        axis.grid(True, which="minor", axis="y", color="0.92", linewidth=0.4)
    axes[0].set_ylabel("Validation meta-loss")
    axes[0].set_xticks([1, 5, 10, 15, 20])
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[0].legend(frameon=True, framealpha=0.96, edgecolor="0.8")
    _save(figure, output_dir / "mnist_validation_metaloss")


def _plot_mpc(data_dir: Path, output_dir: Path, *, log_y: bool) -> None:
    with np.load(data_dir / "mpc" / "closed_loop_raw_metrics.npz") as payload:
        arrays = {key: payload[key].copy() for key in payload.files}
    budgets = arrays["budgets"]
    shown = budgets > 0
    denominator = arrays["osqp_cost"].mean()
    figure, axis = plt.subplots(figsize=(6.2, 3.5), layout="constrained")
    for method in MPC_METHODS:
        values = arrays[f"{method}_cost"]
        mean = values.mean(axis=-1) if method == "pgd" else values.mean(axis=(0, 2))
        label, color = STYLES[method]
        axis.plot(budgets[shown], mean[shown] / denominator, "o-", color=color,
                  label=label, linewidth=2)
    axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
    axis.axvline(50, color="black", linestyle="--", linewidth=1, zorder=1)
    if log_y:
        axis.set_yscale("log")
        axis.set_ylim(bottom=0.99)
    axis.set_xlim(float(budgets[shown][0]), min(200, budgets.max()))
    axis.set_xlabel("Iteration count per MPC step")
    axis.set_ylabel("Mean normalized closed-loop cost")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8)
    suffix = "logy" if log_y else "linear"
    _save(figure, output_dir / f"mpc_closed_loop_cost_{suffix}")


def main() -> None:
    args = parse_args()
    _style(usetex=args.usetex)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curves, selections = _load_mnist(args.data_dir)
    _plot_mnist_gap(curves, args.output_dir)
    _plot_mnist_guard(selections, args.output_dir)
    _plot_mnist_training(args.data_dir, args.output_dir)
    _plot_mpc(args.data_dir, args.output_dir, log_y=False)
    _plot_mpc(args.data_dir, args.output_dir, log_y=True)
    print(f"Generated figures in {args.output_dir}")


if __name__ == "__main__":
    main()

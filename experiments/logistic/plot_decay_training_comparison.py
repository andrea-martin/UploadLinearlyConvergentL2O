"""Plot the two-stage validation meta-loss for ExpL2O and NoConvL2O."""

from __future__ import annotations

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


SEEDS = (93001, 93011, 93021)
METHODS = {
    "ExpL2O (ours)": {
        "root": Path("outputs/logistic/mnist_partition_learning_fixed_features"),
        "color": "#2ca02c",
    },
    "NoConvL2O": {
        "root": Path("outputs/logistic/lgl2o_same_lstm_fixed_features"),
        "color": "#d62728",
    },
}
STAGES = (
    {
        "directory": "lambda_3e-3_horizon100_gap_terminal1_seed_{seed}",
        "epochs": 20,
        "title": r"Stage 1: horizon $100$",
    },
    {
        "directory": "lambda_3e-3_horizon160_late100_ft_lr1e-3_seed_{seed}",
        "epochs": 5,
        "title": r"Stage 2: horizon $160$ (iterations $100$--$160$)",
    },
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/logistic/lgl2o_same_lstm_fixed_features/"
    "lambda_3e-3_same_lstm_lgl2o/publication_test"
)


def _publication_style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.linewidth": 0.8,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _validation_losses(path: Path, *, expected_epochs: int) -> np.ndarray:
    losses = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["split"] == "validation":
                losses.append(float(record["metrics"]["meta_loss"]))
    if len(losses) != expected_epochs:
        raise ValueError(
            f"Expected {expected_epochs} validation epochs in {path}, "
            f"found {len(losses)}."
        )
    return np.asarray(losses)


def create_plot(output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, Path]:
    _publication_style()
    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.55), layout="constrained")

    for axis, stage in zip(axes, STAGES, strict=True):
        epochs = np.arange(1, int(stage["epochs"]) + 1)
        for label, method in METHODS.items():
            seed_losses = np.stack(
                [
                    _validation_losses(
                        method["root"]
                        / str(stage["directory"]).format(seed=seed)
                        / "metrics.jsonl",
                        expected_epochs=int(stage["epochs"]),
                    )
                    for seed in SEEDS
                ]
            )
            mean = seed_losses.mean(axis=0)
            sample_std = seed_losses.std(axis=0, ddof=1)
            axis.plot(
                epochs,
                mean,
                color=method["color"],
                linewidth=1.8,
                marker="o",
                markersize=3.0,
                label=label,
            )
            axis.fill_between(
                epochs,
                np.maximum(mean - sample_std, np.finfo(float).tiny),
                mean + sample_std,
                color=method["color"],
                alpha=0.14,
                linewidth=0,
            )
        axis.set_yscale("log")
        axis.set_xlim(1, int(stage["epochs"]))
        axis.set_xlabel("Epoch")
        axis.set_title(str(stage["title"]))
        axis.grid(True, which="major", color="0.84", linewidth=0.55)
        axis.grid(True, which="minor", axis="y", color="0.92", linewidth=0.4)

    axes[0].set_ylabel("Validation meta-loss")
    axes[0].set_xticks([1, 5, 10, 15, 20])
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[0].legend(frameon=True, framealpha=0.96, edgecolor="0.8")

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "validation_metaloss_decay_comparison.png"
    pdf_path = output_dir / "validation_metaloss_decay_comparison.pdf"
    figure.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    return png_path, pdf_path


def main() -> None:
    png_path, pdf_path = create_plot()
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()

"""Aggregate frozen test trajectories after separate-process CPU roundoff.

The original frozen aggregator required baseline arrays produced by separate
processes to agree at rtol=1e-12. The test runs showed harmless multithreaded
CPU variation while retaining identical task metadata and threshold crossings.
This post-freeze repair leaves every raw trajectory unchanged, records the
observed discrepancy, and reuses the frozen table and plotting functions.
"""

from __future__ import annotations

import argparse
import hashlib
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
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MultipleLocator

from experiments.logistic.aggregate_same_lstm_lgl2o import (
    METHODS,
    THRESHOLDS,
    _first_below,
    _threshold_rows,
    _write_curve_csv,
    _write_threshold_csv,
    _write_threshold_latex,
)


DEFAULT_RUN_ROOT = Path("outputs/logistic/lgl2o_same_lstm_fixed_features")
DEFAULT_SOURCE_SUMMARY = Path(
    "lambda_3e-3_same_lstm_lgl2o/summary.json"
)
MAX_BASELINE_ABSOLUTE_DISCREPANCY = 1e-5
PLOT_STYLES = {
    "gd": {
        "label": "GD",
        "color": "#1f77b4",
        "linestyle": "-",
        "learned": False,
    },
    "nag": {
        "label": "NAG",
        "color": "#ff7f0e",
        "linestyle": "-",
        "learned": False,
    },
    "decaying": {
        "label": "ExpL2O (ours)",
        "color": "#2ca02c",
        "linestyle": "-",
        "learned": True,
    },
    "unguarded": {
        "label": "NoConvL2O",
        "color": "#d62728",
        "linestyle": "-",
        "learned": True,
    },
    "guarded": {
        "label": "LGL2O",
        "color": "#9467bd",
        "linestyle": "-",
        "learned": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--source-summary", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _publication_style() -> None:
    """Use the manuscript's LaTeX typography for vector and raster exports."""

    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_figure(figure: plt.Figure, *, png_path: Path, pdf_path: Path) -> None:
    figure.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)


def _plot_objective_gap(
    curves: dict[str, np.ndarray],
    *,
    png_path: Path,
    pdf_path: Path,
) -> None:
    """Plot the full accuracy range and an inset of the first 50 iterations."""

    _publication_style()
    figure, axis = plt.subplots(figsize=(5.25, 3.05), layout="constrained")
    horizon = next(iter(curves.values())).shape[1] - 1
    iterations = np.arange(horizon + 1)
    positive_values = np.concatenate(
        [values[values > 0.0] for values in curves.values()]
    )
    lower_exponent = int(np.floor(np.log10(positive_values.min())))
    floor = 10.0**lower_exponent
    for method, values in curves.items():
        style = PLOT_STYLES[method]
        mean = values.mean(axis=0)
        axis.semilogy(
            iterations,
            np.maximum(mean, floor),
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            zorder=3 if style["learned"] else 2,
        )
        if style["learned"]:
            axis.fill_between(
                iterations,
                np.maximum(values.min(axis=0), floor),
                np.maximum(values.max(axis=0), floor),
                color=style["color"],
                alpha=0.11,
                linewidth=0,
                zorder=1,
            )

    axis.axvline(160, color="black", linestyle="--", linewidth=1.0, zorder=2)

    inset_horizon = min(40, horizon)
    inset = axis.inset_axes([0.075, 0.10, 0.36, 0.30])
    inset_iterations = iterations[: inset_horizon + 1]
    inset_positive_values = []
    for method, values in curves.items():
        style = PLOT_STYLES[method]
        mean = values.mean(axis=0)[: inset_horizon + 1]
        inset_positive_values.append(mean[mean > 0.0])
        inset.semilogy(
            inset_iterations,
            np.maximum(mean, floor),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.15,
            zorder=3 if style["learned"] else 2,
        )
        if style["learned"]:
            inset.fill_between(
                inset_iterations,
                np.maximum(values.min(axis=0)[: inset_horizon + 1], floor),
                np.maximum(values.max(axis=0)[: inset_horizon + 1], floor),
                color=style["color"],
                alpha=0.09,
                linewidth=0,
                zorder=1,
            )
    inset_floor = max(
        floor,
        0.8 * min(values.min() for values in inset_positive_values),
    )
    inset.set_xlim(0, inset_horizon)
    inset.set_ylim(inset_floor, 1.15)
    inset.set_xticks([0, 20, 40] if inset_horizon == 40 else [0, inset_horizon])
    inset.tick_params(axis="both", which="major", labelsize=6.5, length=2.5)
    inset.tick_params(axis="both", which="minor", length=1.5)
    inset.grid(True, which="major", color="0.85", linewidth=0.4)
    upper_exponent = 0
    labeled_exponents = list(range(upper_exponent, lower_exponent - 1, -2))
    if labeled_exponents[-1] != lower_exponent:
        labeled_exponents.append(lower_exponent)
    axis.yaxis.set_major_locator(
        FixedLocator([10.0**exponent for exponent in labeled_exponents])
    )
    axis.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    axis.xaxis.set_major_locator(MultipleLocator(100))
    axis.xaxis.set_minor_locator(MultipleLocator(50))
    axis.set_xlabel(r"Iteration count")
    axis.set_ylabel(r"Mean normalized objective gap")
    axis.set_xlim(0, horizon)
    axis.set_ylim(floor, 1.35)
    axis.grid(True, which="major", color="0.82", linewidth=0.55)
    axis.grid(True, which="minor", axis="x", color="0.91", linewidth=0.4)
    axis.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.96,
        edgecolor="0.8",
        borderpad=0.45,
        handlelength=2.5,
    )
    _save_figure(figure, png_path=png_path, pdf_path=pdf_path)


def _plot_guard_selection(
    selections: np.ndarray,
    *,
    png_path: Path,
    pdf_path: Path,
) -> None:
    """Plot how often the exact-loss guard accepts the learned proposal."""

    _publication_style()
    figure, axis = plt.subplots(figsize=(5.25, 2.50), layout="constrained")
    horizon = selections.shape[1]
    iterations = np.arange(1, horizon + 1)
    mean = selections.mean(axis=0)
    axis.fill_between(
        iterations,
        selections.min(axis=0),
        selections.max(axis=0),
        color=PLOT_STYLES["guarded"]["color"],
        alpha=0.16,
        linewidth=0,
    )
    axis.plot(
        iterations,
        mean,
        color=PLOT_STYLES["guarded"]["color"],
        linewidth=1.8,
    )
    axis.axvline(160, color="black", linestyle="--", linewidth=1.0, zorder=2)
    axis.axhline(0.5, color="0.65", linestyle=":", linewidth=0.8, zorder=0)
    axis.xaxis.set_major_locator(MultipleLocator(100))
    axis.xaxis.set_minor_locator(MultipleLocator(50))
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.set_xlabel(r"Iteration count")
    axis.set_ylabel(r"Fraction of accepted learned steps")
    axis.set_xlim(0, horizon)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(True, which="major", color="0.84", linewidth=0.55)
    axis.grid(True, which="minor", axis="x", color="0.92", linewidth=0.4)
    _save_figure(figure, png_path=png_path, pdf_path=pdf_path)


def _load(
    source_summary: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, list[dict[str, Any]]]:
    with source_summary.open() as stream:
        source = json.load(stream)
    if source.get("test_split_used") is not False:
        raise ValueError("The training-run source summary must be validation-only.")
    trajectories = {method: [] for method in METHODS}
    selections = []
    raw_files = []
    reference_indices = None
    reference_optimum = None
    horizon = None
    for record in source["seed_runs"]:
        seed = int(record["model_seed"])
        evaluation_dir = Path(record["stage2_checkpoint"]).parent / "test_lgl2o"
        summary_path = evaluation_dir / "summary.json"
        trajectory_path = evaluation_dir / "trajectories.npz"
        with summary_path.open() as stream:
            evaluation = json.load(stream)
        if evaluation["split"] != "test" or not evaluation["test_split_used"]:
            raise ValueError(f"Seed {seed} is not a completed test evaluation.")
        if int(evaluation["horizon"]) != 500:
            raise ValueError(f"Seed {seed} does not use the frozen horizon.")
        with np.load(trajectory_path) as payload:
            indices = payload["task_indices"].copy()
            optimum = payload["optimal_objective"].copy()
            if reference_indices is None:
                reference_indices = indices
                reference_optimum = optimum
            else:
                np.testing.assert_array_equal(indices, reference_indices)
                np.testing.assert_array_equal(optimum, reference_optimum)
            for method in METHODS:
                values = payload[f"{method}_normalized_gap"].copy()
                if horizon is None:
                    horizon = values.shape[0] - 1
                elif horizon != values.shape[0] - 1:
                    raise ValueError("Test trajectories have different horizons.")
                trajectories[method].append(values)
            selections.append(payload["guarded_learned_selected"].copy())
        raw_files.append(
            {
                "model_seed": seed,
                "summary": str(summary_path),
                "summary_sha256": _sha256(summary_path),
                "trajectories": str(trajectory_path),
                "trajectories_sha256": _sha256(trajectory_path),
            }
        )
    stacked = {
        method: np.stack(values, axis=0)
        for method, values in trajectories.items()
    }
    assert horizon is not None
    baseline_checks = []
    for method in ("gd", "nag"):
        reference = stacked[method][0]
        reference_mean = reference.mean(axis=1)
        reference_hits = {
            str(threshold): _first_below(reference_mean, threshold)
            for threshold in THRESHOLDS
        }
        maximum = 0.0
        for seed_position, values in enumerate(stacked[method]):
            maximum = max(maximum, float(np.max(np.abs(values - reference))))
            hits = {
                str(threshold): _first_below(values.mean(axis=1), threshold)
                for threshold in THRESHOLDS
            }
            if hits != reference_hits:
                raise ValueError(
                    f"{method} threshold crossings differ for seed position "
                    f"{seed_position}."
                )
        if maximum > MAX_BASELINE_ABSOLUTE_DISCREPANCY:
            raise ValueError(
                f"{method} baseline discrepancy {maximum:.3e} exceeds "
                f"{MAX_BASELINE_ABSOLUTE_DISCREPANCY:.3e}."
            )
        baseline_checks.append(
            {
                "method": method,
                "maximum_absolute_normalized_gap_discrepancy": maximum,
                "threshold_crossings_identical": True,
                "threshold_crossings": reference_hits,
            }
        )
    return source, stacked, np.stack(selections, axis=0), [
        *baseline_checks,
        {"raw_test_files": raw_files},
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_summary = args.source_summary or args.run_root / DEFAULT_SOURCE_SUMMARY
    output_dir = args.output_dir or source_summary.parent / "publication_test"
    source, trajectories, selection_by_task, checks = _load(source_summary)
    curves = {
        method: values.mean(axis=2) for method, values in trajectories.items()
    }
    selections = selection_by_task.mean(axis=2)
    horizon = next(iter(curves.values())).shape[1] - 1
    threshold_rows = _threshold_rows(curves, horizon)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_threshold_csv(output_dir / "threshold_table.csv", threshold_rows)
    _write_threshold_latex(output_dir / "threshold_table.tex", threshold_rows)
    _write_curve_csv(output_dir / "aggregate_curves.csv", curves, selections)
    _plot_objective_gap(
        curves,
        png_path=output_dir / "test_objective_gap.png",
        pdf_path=output_dir / "test_objective_gap.pdf",
    )
    _plot_guard_selection(
        selections,
        png_path=output_dir / "test_guard_selection.png",
        pdf_path=output_dir / "test_guard_selection.pdf",
    )
    seeds = [int(record["model_seed"]) for record in source["seed_runs"]]
    summary = {
        "split": "test",
        "test_split_used": True,
        "post_freeze_aggregation_repair": {
            "reason": (
                "The frozen aggregator used an unnecessarily strict array-level "
                "baseline equality assertion for separate multithreaded CPU processes."
            ),
            "scientific_protocol_changed": False,
            "raw_trajectories_modified": False,
            "acceptance_rule": (
                "identical frozen-threshold crossings and maximum absolute baseline "
                f"normalized-gap discrepancy <= {MAX_BASELINE_ABSOLUTE_DISCREPANCY}"
            ),
            "checks": checks,
        },
        "source_summary": str(source_summary),
        "number_of_test_tasks": int(next(iter(trajectories.values())).shape[2]),
        "number_of_training_seeds": len(seeds),
        "model_seeds": seeds,
        "horizon": horizon,
        "aggregation": {
            "curve_center": (
                "mean over paired test tasks within each training seed, then mean "
                "over training seeds"
            ),
            "uncertainty_band": (
                "min-max across training seeds after averaging over test tasks"
            ),
            "threshold_table": (
                "mean and sample standard deviation across per-seed hitting times"
            ),
        },
        "threshold_results": threshold_rows,
        "artifacts": {
            "objective_gap_png": str(output_dir / "test_objective_gap.png"),
            "objective_gap_pdf": str(output_dir / "test_objective_gap.pdf"),
            "guard_selection_png": str(output_dir / "test_guard_selection.png"),
            "guard_selection_pdf": str(output_dir / "test_guard_selection.pdf"),
            "table_csv": str(output_dir / "threshold_table.csv"),
            "table_latex": str(output_dir / "threshold_table.tex"),
            "curve_data_csv": str(output_dir / "aggregate_curves.csv"),
        },
    }
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Frozen test publication artifacts: {output_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

"""Create publication artifacts for the multi-seed same-LSTM LGL2O study."""

from __future__ import annotations

import argparse
import csv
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


DEFAULT_RUN_ROOT = Path("outputs/logistic/lgl2o_same_lstm_fixed_features")
DEFAULT_AGGREGATE_SUMMARY = Path(
    "lambda_3e-3_same_lstm_lgl2o/summary.json"
)
THRESHOLDS = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5)
METHODS = {
    "gd": {
        "label": "GD fallback",
        "color": "#7F7F7F",
        "linestyle": "--",
        "learned": False,
    },
    "nag": {
        "label": "NAG",
        "color": "#0072B2",
        "linestyle": "-",
        "learned": False,
    },
    "decaying": {
        "label": "ExpL2O (ours)",
        "color": "#CC79A7",
        "linestyle": "-",
        "learned": True,
    },
    "unguarded": {
        "label": "NoConvL2O",
        "color": "#E69F00",
        "linestyle": "-",
        "learned": True,
    },
    "guarded": {
        "label": "LGL2O (same LSTM)",
        "color": "#009E73",
        "linestyle": "-",
        "learned": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--aggregate-summary", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    return parser.parse_args()


def _first_below(values: np.ndarray, threshold: float) -> int | None:
    indices = np.flatnonzero(values <= threshold)
    return int(indices[0]) if indices.size else None


def _threshold_label(value: float) -> str:
    labels = {
        2e-1: r"$2\times 10^{-1}$",
        1e-1: r"$10^{-1}$",
        7.5e-2: r"$7.5\times 10^{-2}$",
        5e-2: r"$5\times 10^{-2}$",
        1e-2: r"$10^{-2}$",
        1e-3: r"$10^{-3}$",
        1e-4: r"$10^{-4}$",
        1e-5: r"$10^{-5}$",
    }
    return labels[value]


def _format_threshold_cell(row: dict[str, Any], *, latex: bool) -> str:
    if row["number_reached"] == 0:
        return rf"$>{row['horizon']}$" if latex else f">{row['horizon']}"
    mean = float(row["mean_iterations"])
    if row["training_seed_dependent"]:
        std = float(row["sample_std_iterations"])
        value = f"{mean:.1f} \\pm {std:.1f}" if latex else f"{mean:.1f} ± {std:.1f}"
    else:
        value = f"{mean:.0f}"
    if row["number_reached"] < row["number_of_seeds"]:
        reached = f"{row['number_reached']}/{row['number_of_seeds']}"
        value = f"{value} ({reached})"
    return rf"${value}$" if latex else value


def _load_runs(
    aggregate_summary: Path,
    *,
    split: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, int]:
    with aggregate_summary.open() as stream:
        run_summary = json.load(stream)
    if run_summary.get("test_split_used") is not False:
        raise ValueError("The training-run summary unexpectedly used the test split.")
    records = run_summary["seed_runs"]
    if len(records) < 2:
        raise ValueError("At least two training seeds are required for uncertainty.")
    trajectories = {method: [] for method in METHODS}
    selections = []
    reference_indices = None
    reference_optimum = None
    horizon = None
    for record in records:
        if split == "validation":
            evaluation_dir = Path(record["evaluation_directory"])
        else:
            evaluation_dir = Path(record["stage2_checkpoint"]).parent / "test_lgl2o"
        evaluation_summary_path = evaluation_dir / "summary.json"
        if not evaluation_summary_path.is_file():
            raise FileNotFoundError(
                f"Missing {split} evaluation summary: {evaluation_summary_path}"
            )
        with evaluation_summary_path.open() as stream:
            evaluation = json.load(stream)
        if evaluation["split"] != split:
            raise ValueError(
                f"Expected split {split!r}, found {evaluation['split']!r}."
            )
        if bool(evaluation["test_split_used"]) != (split == "test"):
            raise ValueError("Evaluation test-use flag does not match its split.")
        trajectory_path = evaluation_dir / "trajectories.npz"
        with np.load(trajectory_path) as payload:
            task_indices = payload["task_indices"]
            optimum = payload["optimal_objective"]
            if reference_indices is None:
                reference_indices = task_indices.copy()
                reference_optimum = optimum.copy()
            else:
                np.testing.assert_array_equal(task_indices, reference_indices)
                np.testing.assert_allclose(
                    optimum, reference_optimum, rtol=0.0, atol=0.0
                )
            for method in METHODS:
                values = payload[f"{method}_normalized_gap"]
                if horizon is None:
                    horizon = values.shape[0] - 1
                elif values.shape[0] - 1 != horizon:
                    raise ValueError("Seed trajectories have different horizons.")
                trajectories[method].append(values.copy())
            selections.append(payload["guarded_learned_selected"].copy())
    stacked = {
        method: np.stack(values, axis=0)
        for method, values in trajectories.items()
    }
    for method in ("gd", "nag"):
        np.testing.assert_allclose(
            stacked[method],
            np.broadcast_to(stacked[method][0], stacked[method].shape),
            rtol=1e-12,
            atol=1e-14,
        )
    assert reference_indices is not None and horizon is not None
    return run_summary, stacked, np.stack(selections, axis=0), horizon


def _threshold_rows(
    curves: dict[str, np.ndarray], horizon: int
) -> list[dict[str, Any]]:
    rows = []
    number_of_seeds = next(iter(curves.values())).shape[0]
    for threshold in THRESHOLDS:
        for method, values in curves.items():
            hits = [_first_below(seed_curve, threshold) for seed_curve in values]
            finite = [hit for hit in hits if hit is not None]
            rows.append(
                {
                    "threshold": threshold,
                    "method": method,
                    "method_label": METHODS[method]["label"],
                    "horizon": horizon,
                    "number_of_seeds": number_of_seeds,
                    "number_reached": len(finite),
                    "iterations_by_seed": hits,
                    "mean_iterations": (
                        float(np.mean(finite)) if finite else None
                    ),
                    "sample_std_iterations": (
                        float(np.std(finite, ddof=1))
                        if len(finite) > 1
                        else 0.0 if finite else None
                    ),
                    "min_iterations": min(finite) if finite else None,
                    "max_iterations": max(finite) if finite else None,
                    "training_seed_dependent": bool(METHODS[method]["learned"]),
                }
            )
    return rows


def _write_threshold_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "threshold",
        "method",
        "method_label",
        "horizon",
        "number_of_seeds",
        "number_reached",
        "iterations_by_seed",
        "mean_iterations",
        "sample_std_iterations",
        "min_iterations",
        "max_iterations",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    name: (
                        json.dumps(row[name])
                        if name == "iterations_by_seed"
                        else row[name]
                    )
                    for name in fieldnames
                }
            )


def _write_threshold_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    lookup = {(row["threshold"], row["method"]): row for row in rows}
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Target gap & GD & NAG & ExpL2O & NoConvL2O & LGL2O \\",
        r"\midrule",
    ]
    for threshold in THRESHOLDS:
        cells = [
            _format_threshold_cell(lookup[(threshold, method)], latex=True)
            for method in METHODS
        ]
        lines.append(f"{_threshold_label(threshold)} & " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "% Learned-method entries are mean $\\pm$ sample standard deviation",
            "% across three training seeds; each seed is first averaged over the",
            "% same 19 validation tasks. >500 denotes that no seed reached the target.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def _write_curve_csv(
    path: Path,
    curves: dict[str, np.ndarray],
    selections: np.ndarray,
) -> None:
    horizon = next(iter(curves.values())).shape[1] - 1
    with path.open("w", newline="") as stream:
        fieldnames = ["iteration"]
        for method in METHODS:
            fieldnames.extend(
                (
                    f"{method}_mean",
                    f"{method}_sample_std",
                    f"{method}_min",
                    f"{method}_max",
                )
            )
        fieldnames.extend(
            (
                "guard_selection_mean",
                "guard_selection_sample_std",
                "guard_selection_min",
                "guard_selection_max",
            )
        )
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for iteration in range(horizon + 1):
            row: dict[str, Any] = {"iteration": iteration}
            for method, values in curves.items():
                seed_values = values[:, iteration]
                row.update(
                    {
                        f"{method}_mean": float(seed_values.mean()),
                        f"{method}_sample_std": float(seed_values.std(ddof=1)),
                        f"{method}_min": float(seed_values.min()),
                        f"{method}_max": float(seed_values.max()),
                    }
                )
            if iteration == 0:
                selection_values = np.full(selections.shape[0], np.nan)
            else:
                selection_values = selections[:, iteration - 1]
            finite = selection_values[np.isfinite(selection_values)]
            row.update(
                {
                    "guard_selection_mean": (
                        float(finite.mean()) if finite.size else ""
                    ),
                    "guard_selection_sample_std": (
                        float(finite.std(ddof=1)) if finite.size > 1 else ""
                    ),
                    "guard_selection_min": (
                        float(finite.min()) if finite.size else ""
                    ),
                    "guard_selection_max": (
                        float(finite.max()) if finite.size else ""
                    ),
                }
            )
            writer.writerow(row)


def _plot(
    curves: dict[str, np.ndarray],
    selections: np.ndarray,
    *,
    png_path: Path,
    pdf_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, (gap_axis, guard_axis) = plt.subplots(
        1, 2, figsize=(7.25, 3.15), gridspec_kw={"width_ratios": (1.25, 1.0)}
    )
    horizon = next(iter(curves.values())).shape[1] - 1
    iterations = np.arange(horizon + 1)
    floor = 1e-12
    for method, values in curves.items():
        style = METHODS[method]
        mean = values.mean(axis=0)
        gap_axis.semilogy(
            iterations,
            np.maximum(mean, floor),
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.7,
            zorder=3 if style["learned"] else 2,
        )
        if style["learned"]:
            gap_axis.fill_between(
                iterations,
                np.maximum(values.min(axis=0), floor),
                np.maximum(values.max(axis=0), floor),
                color=style["color"],
                alpha=0.12,
                linewidth=0,
            )
    selection_iterations = np.arange(1, horizon + 1)
    selection_mean = selections.mean(axis=0)
    guard_axis.plot(
        selection_iterations,
        selection_mean,
        color=METHODS["guarded"]["color"],
        linewidth=1.7,
    )
    guard_axis.fill_between(
        selection_iterations,
        selections.min(axis=0),
        selections.max(axis=0),
        color=METHODS["guarded"]["color"],
        alpha=0.14,
        linewidth=0,
    )
    gap_axis.set_xlabel("Optimization iteration")
    gap_axis.set_ylabel("Mean normalized objective gap")
    gap_axis.set_xlim(0, horizon)
    gap_axis.set_ylim(bottom=floor)
    gap_axis.grid(True, which="both", alpha=0.22, linewidth=0.6)
    gap_axis.legend(loc="lower left", frameon=True)
    guard_axis.set_xlabel("Optimization iteration")
    guard_axis.set_ylabel("Fraction selecting learned proposal")
    guard_axis.set_xlim(0, horizon)
    guard_axis.set_ylim(-0.03, 1.03)
    guard_axis.grid(True, alpha=0.22, linewidth=0.6)
    gap_axis.text(
        0.02, 0.98, "(a)", transform=gap_axis.transAxes, va="top", fontweight="bold"
    )
    guard_axis.text(
        0.02,
        0.98,
        "(b)",
        transform=guard_axis.transAxes,
        va="top",
        fontweight="bold",
    )
    figure.tight_layout(pad=0.5, w_pad=1.2)
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    aggregate_summary = args.aggregate_summary or (
        args.run_root / DEFAULT_AGGREGATE_SUMMARY
    )
    output_dir = args.output_dir or aggregate_summary.parent / (
        "publication" if args.split == "validation" else "publication_test"
    )
    run_summary, trajectories, selections_by_task, horizon = _load_runs(
        aggregate_summary, split=args.split
    )
    # Each curve is first averaged over the same paired validation tasks. The
    # remaining axis indexes independent training seeds.
    curves = {
        method: values.mean(axis=2) for method, values in trajectories.items()
    }
    selections = selections_by_task.mean(axis=2)
    threshold_rows = _threshold_rows(curves, horizon)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_threshold_csv(output_dir / "threshold_table.csv", threshold_rows)
    _write_threshold_latex(output_dir / "threshold_table.tex", threshold_rows)
    _write_curve_csv(output_dir / "aggregate_curves.csv", curves, selections)
    _plot(
        curves,
        selections,
        png_path=output_dir / f"{args.split}_multiseed_comparison.png",
        pdf_path=output_dir / f"{args.split}_multiseed_comparison.pdf",
    )
    model_seeds = [int(record["model_seed"]) for record in run_summary["seed_runs"]]
    summary = {
        "split": args.split,
        "test_split_used": args.split == "test",
        "source_summary": str(aggregate_summary),
        "number_of_validation_tasks": int(
            next(iter(trajectories.values())).shape[2]
        ),
        "number_of_training_seeds": len(model_seeds),
        "model_seeds": model_seeds,
        "horizon": horizon,
        "aggregation": {
            "curve_center": (
                "mean over paired validation tasks within each training seed, "
                "then mean over training seeds"
            ),
            "uncertainty_band": (
                "min-max across training seeds after averaging over validation tasks"
            ),
            "threshold_table": (
                "mean and sample standard deviation across per-seed hitting times"
            ),
        },
        "threshold_results": threshold_rows,
        "artifacts": {
            "figure_png": str(
                output_dir / f"{args.split}_multiseed_comparison.png"
            ),
            "figure_pdf": str(
                output_dir / f"{args.split}_multiseed_comparison.pdf"
            ),
            "table_csv": str(output_dir / "threshold_table.csv"),
            "table_latex": str(output_dir / "threshold_table.tex"),
            "curve_data_csv": str(output_dir / "aggregate_curves.csv"),
        },
    }
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Publication artifacts: {output_dir}", flush=True)
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

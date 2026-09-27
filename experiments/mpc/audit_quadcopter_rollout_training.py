"""Audit multiseed rollout-training histories without retraining models."""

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

from experiments.mpc.run_quadcopter_rollout_multiseed import parse_seed_indices
from experiments.mpc.train_quadcopter_rollout_smoke import BASE_MODEL_SEED
from l2o.training import load_checkpoint


DEFAULT_MODEL_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256"
)
METRICS = (
    "meta_loss",
    "terminal_normalized_objective_gap",
    "terminal_projected_gradient_residual",
    "terminal_objective",
    "mean_augmentation_norm",
    "max_augmentation_norm",
    "max_constraint_violation",
    "max_envelope_violation",
)
SEED_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed-indices", type=parse_seed_indices, default=(0, 1, 2))
    parser.add_argument(
        "--recent-window",
        type=int,
        default=5,
        help="Final epochs used for recent validation-trend diagnostics.",
    )
    return parser.parse_args()


def load_metric_history(path: Path) -> list[dict[str, Any]]:
    """Load and validate one append-only JSON-lines metric history."""

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}.") from error
            if record.get("split") not in {"train", "validation"}:
                raise ValueError(f"Unexpected split at {path}:{line_number}.")
            metrics = record.get("metrics")
            if not isinstance(metrics, dict) or "meta_loss" not in metrics:
                raise ValueError(f"Missing metrics at {path}:{line_number}.")
            records.append(record)
    if not records:
        raise ValueError(f"No metric records found in {path}.")
    return records


def _split_records(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    by_split = {
        split: sorted(
            (record for record in records if record["split"] == split),
            key=lambda record: int(record["epoch"]),
        )
        for split in ("train", "validation")
    }
    for split, split_records in by_split.items():
        epochs = [int(record["epoch"]) for record in split_records]
        if len(set(epochs)) != len(epochs):
            raise ValueError(f"Duplicate {split} epoch records.")
        if epochs != list(range(epochs[-1] + 1)):
            raise ValueError(f"{split} epoch history is not contiguous from zero.")
    if [record["epoch"] for record in by_split["train"]] != [
        record["epoch"] for record in by_split["validation"]
    ]:
        raise ValueError("Train and validation epoch histories do not align.")
    return by_split


def _metric_values(
    records: list[dict[str, Any]], metric: str
) -> np.ndarray:
    values = np.asarray(
        [record["metrics"].get(metric, np.nan) for record in records],
        dtype=np.float64,
    )
    return values


def audit_seed(
    *,
    run_dir: Path,
    recent_window: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Audit one run and cross-check its saved best/latest checkpoints."""

    if recent_window < 2:
        raise ValueError("recent_window must be at least two.")
    records = load_metric_history(run_dir / "metrics.jsonl")
    by_split = _split_records(records)
    epochs = np.asarray(
        [int(record["epoch"]) for record in by_split["validation"]],
        dtype=np.int64,
    )
    if recent_window > len(epochs):
        raise ValueError("recent_window exceeds the number of recorded epochs.")
    train_loss = _metric_values(by_split["train"], "meta_loss")
    validation_loss = _metric_values(by_split["validation"], "meta_loss")
    if not np.isfinite(train_loss).all() or not np.isfinite(validation_loss).all():
        raise ValueError("Meta-loss history contains nonfinite values.")
    best_index = int(np.argmin(validation_loss))
    best_epoch = int(epochs[best_index])
    best_checkpoint = load_checkpoint(run_dir / "best.pt", map_location="cpu")
    latest_checkpoint = load_checkpoint(run_dir / "latest.pt", map_location="cpu")
    if int(best_checkpoint["epoch"]) != best_epoch:
        raise ValueError("best.pt does not match the minimum validation metaloss.")
    if int(latest_checkpoint["epoch"]) != int(epochs[-1]):
        raise ValueError("latest.pt does not match the final metric epoch.")
    np.testing.assert_allclose(
        float(best_checkpoint["best_validation_metric"]),
        validation_loss[best_index],
        rtol=1e-12,
        atol=1e-15,
    )

    recent_epochs = epochs[-recent_window:].astype(np.float64)
    recent_log_loss = np.log(validation_loss[-recent_window:])
    recent_log_slope = float(np.polyfit(recent_epochs, recent_log_loss, 1)[0])
    final_loss = float(validation_loss[-1])
    best_loss = float(validation_loss[best_index])
    last_quarter_start = int(np.floor(0.75 * len(epochs)))
    gradient_norm = _metric_values(by_split["train"], "preclip_gradient_norm")
    training_config = best_checkpoint["experiment_config"]["training"]
    clip_norm = float(training_config["gradient_clip_norm"])
    seed_summary: dict[str, Any] = {
        "run_directory": str(run_dir),
        "model_seed": int(
            best_checkpoint["experiment_config"]["seeds"]["model"]
        ),
        "dataloader_seed": int(
            best_checkpoint["experiment_config"]["seeds"]["dataloader"]
        ),
        "epochs_recorded": len(epochs),
        "first_epoch": int(epochs[0]),
        "final_epoch": int(epochs[-1]),
        "best_validation_epoch": best_epoch,
        "best_validation_metaloss": best_loss,
        "final_validation_metaloss": final_loss,
        "final_over_best_validation_metaloss": final_loss / best_loss,
        "best_epoch_in_final_quarter": best_index >= last_quarter_start,
        "recent_window": recent_window,
        "recent_validation_log_slope_per_epoch": recent_log_slope,
        "recent_validation_trend": (
            "decreasing" if recent_log_slope < 0 else "increasing"
        ),
        "final_training_metaloss": float(train_loss[-1]),
        "final_validation_minus_online_training_metaloss": float(
            validation_loss[-1] - train_loss[-1]
        ),
        "minimum_terminal_validation_residual": float(
            np.nanmin(
                _metric_values(
                    by_split["validation"],
                    "terminal_projected_gradient_residual",
                )
            )
        ),
        "maximum_constraint_violation": float(
            max(
                np.nanmax(
                    _metric_values(
                        by_split[split], "max_constraint_violation"
                    )
                )
                for split in ("train", "validation")
            )
        ),
        "maximum_envelope_violation": float(
            max(
                np.nanmax(
                    _metric_values(by_split[split], "max_envelope_violation")
                )
                for split in ("train", "validation")
            )
        ),
        "gradient_clip_norm": clip_norm,
        "fraction_epochs_preclip_gradient_above_clip": float(
            np.mean(gradient_norm > clip_norm)
        ),
        "training_duration_seconds": float(
            sum(float(record["duration_seconds"]) for record in by_split["train"])
        ),
        "validation_duration_seconds": float(
            sum(
                float(record["duration_seconds"])
                for record in by_split["validation"]
            )
        ),
    }
    long_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {"epoch": epochs}
    for split, split_records in by_split.items():
        for metric in (*METRICS, "preclip_gradient_norm"):
            arrays[f"{split}_{metric}"] = _metric_values(split_records, metric)
        for record in split_records:
            row: dict[str, Any] = {
                "run_directory": str(run_dir),
                "model_seed": seed_summary["model_seed"],
                "dataloader_seed": seed_summary["dataloader_seed"],
                "epoch": int(record["epoch"]),
                "split": split,
                "global_step": int(record["global_step"]),
                "duration_seconds": float(record["duration_seconds"]),
                "is_selected_best_epoch": int(record["epoch"]) == best_epoch,
            }
            for metric in (*METRICS, "preclip_gradient_norm"):
                row[metric] = record["metrics"].get(metric)
            long_rows.append(row)
    return seed_summary, long_rows, arrays


def _aggregate_decision(seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    late_count = sum(
        bool(summary["best_epoch_in_final_quarter"])
        for summary in seed_summaries
    )
    decreasing_count = sum(
        summary["recent_validation_trend"] == "decreasing"
        for summary in seed_summaries
    )
    if late_count == len(seed_summaries) and decreasing_count == len(seed_summaries):
        recommendation = "extend_with_early_stopping"
        rationale = (
            "Every seed selects a late checkpoint and has a decreasing recent "
            "validation trend, so the present epoch cap is likely active."
        )
    elif late_count >= 2 and decreasing_count >= 2:
        recommendation = "limited_extension_with_early_stopping"
        rationale = (
            "Most seeds show late improvement, but evidence is not uniform. "
            "A modest capped extension is justified only with best-checkpoint "
            "selection and a prespecified patience rule."
        )
    else:
        recommendation = "retain_current_epoch_cap"
        rationale = (
            "Validation histories do not consistently improve near the final "
            "epoch; longer training is not presently supported by the audit."
        )
    return {
        "recommendation": recommendation,
        "rationale": rationale,
        "seeds_with_best_epoch_in_final_quarter": late_count,
        "seeds_with_decreasing_recent_validation_trend": decreasing_count,
        "number_of_seeds": len(seed_summaries),
        "suggested_extension_if_run": {
            "maximum_epochs": 40,
            "early_stopping_patience_validation_checks": 8,
            "minimum_delta": 0.0,
            "selection_metric": "validation meta_loss",
            "retain_periodic_checkpoints": True,
        },
    }


def plot_training_audit(
    *,
    seed_summaries: list[dict[str, Any]],
    histories: dict[int, dict[str, np.ndarray]],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(16.0, 9.0))
    for index, summary in enumerate(seed_summaries):
        seed = int(summary["model_seed"])
        arrays = histories[seed]
        epoch = arrays["epoch"]
        color = SEED_COLORS[index % len(SEED_COLORS)]
        label = f"seed {seed}"
        axes[0, 0].semilogy(epoch, arrays["train_meta_loss"], color=color, linestyle="--", alpha=0.75)
        axes[0, 0].semilogy(epoch, arrays["validation_meta_loss"], color=color, marker="o", markersize=3, label=label)
        best_epoch = int(summary["best_validation_epoch"])
        axes[0, 0].scatter(
            best_epoch,
            arrays["validation_meta_loss"][best_epoch],
            marker="*",
            s=110,
            color=color,
            edgecolor="black",
            zorder=5,
        )
        axes[0, 1].semilogy(epoch, arrays["validation_terminal_normalized_objective_gap"], color=color, marker="o", markersize=3, label=label)
        axes[0, 2].semilogy(epoch, arrays["validation_terminal_projected_gradient_residual"], color=color, marker="o", markersize=3, label=label)
        axes[1, 0].plot(epoch, arrays["train_preclip_gradient_norm"], color=color, label=label)
        axes[1, 1].plot(epoch, arrays["validation_mean_augmentation_norm"], color=color, linestyle="--")
        axes[1, 1].plot(epoch, arrays["validation_max_augmentation_norm"], color=color, label=label)
        gap = arrays["validation_meta_loss"] - arrays["train_meta_loss"]
        axes[1, 2].plot(epoch, gap, color=color, marker="o", markersize=3, label=label)
    clip = float(seed_summaries[0]["gradient_clip_norm"])
    axes[1, 0].axhline(clip, color="black", linestyle="--", label="clip threshold")
    axes[1, 2].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title("Metaloss (dashed train, solid validation)")
    axes[0, 1].set_title("Validation terminal normalized gap")
    axes[0, 2].set_title("Validation terminal projected-gradient residual")
    axes[1, 0].set_title("Training pre-clip gradient norm")
    axes[1, 1].set_title("Validation augmentation norm (mean / maximum)")
    axes[1, 2].set_title("Validation minus online training metaloss")
    axes[0, 0].set_ylabel("Metaloss")
    axes[0, 1].set_ylabel("Normalized objective gap")
    axes[0, 2].set_ylabel("Residual")
    axes[1, 0].set_ylabel("Gradient norm")
    axes[1, 1].set_ylabel("Augmentation norm")
    axes[1, 2].set_ylabel("Metric difference")
    for axis in axes.flat:
        axis.set_xlabel("Epoch")
        axis.grid(True, which="both", alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    figure.suptitle("Rollout-trained learned-PGD training audit")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_audit(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    if args.recent_window < 2:
        raise ValueError("recent_window must be at least two.")
    seed_summaries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    histories: dict[int, dict[str, np.ndarray]] = {}
    task_config: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None
    for seed_index in args.seed_indices:
        run_dir = args.model_root / f"seed_{BASE_MODEL_SEED + seed_index}"
        summary, seed_rows, arrays = audit_seed(
            run_dir=run_dir,
            recent_window=args.recent_window,
        )
        checkpoint = load_checkpoint(run_dir / "best.pt", map_location="cpu")
        config = checkpoint["experiment_config"]
        if task_config is None:
            task_config = config["task"]
            training_config = config["training"]
        elif config["task"] != task_config or config["training"] != training_config:
            raise ValueError("Training seeds do not share task/training configuration.")
        seed_summaries.append(summary)
        rows.extend(seed_rows)
        histories[int(summary["model_seed"])] = arrays

    output_dir = args.output_dir or args.model_root / "training_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "training_curves.png"
    csv_path = output_dir / "training_audit.csv"
    plot_training_audit(
        seed_summaries=seed_summaries,
        histories=histories,
        path=figure_path,
    )
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    decision = _aggregate_decision(seed_summaries)
    summary: dict[str, Any] = {
        "model_root": str(args.model_root),
        "number_of_training_seeds": len(seed_summaries),
        "model_seeds": [summary["model_seed"] for summary in seed_summaries],
        "task_config": task_config,
        "training_config": training_config,
        "seed_summaries": seed_summaries,
        "aggregate_decision": decision,
        "retained_checkpoint_limitation": (
            "Only best.pt and latest.pt are retained. Closed-loop performance "
            "cannot be reconstructed for every historical epoch. Future "
            "extensions should retain periodic checkpoints before comparing "
            "closed-loop performance across training epochs."
        ),
        "online_training_metric_caveat": (
            "Each training metric averages batches while model parameters are "
            "being updated within the epoch, whereas validation is evaluated "
            "once after the epoch. Their difference is a diagnostic, not an "
            "unbiased generalization-gap estimate."
        ),
        "test_split_used": False,
        "artifacts": {
            "training_curves": str(figure_path),
            "epoch_metrics_csv": str(csv_path),
        },
    }
    summary_path = output_dir / "seed_summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    summary["artifacts"]["summary_json"] = str(summary_path)
    return output_dir, summary


def main() -> None:
    output_dir, summary = run_audit(parse_args())
    print("Seed  | Best epoch | Best val metaloss | Final / best | Recent trend")
    print("------+------------+-------------------+--------------+-------------")
    for row in summary["seed_summaries"]:
        print(
            f"{row['model_seed']:5d} | "
            f"{row['best_validation_epoch']:10d} | "
            f"{row['best_validation_metaloss']:17.6f} | "
            f"{row['final_over_best_validation_metaloss']:12.3f} | "
            f"{row['recent_validation_trend']}"
        )
    decision = summary["aggregate_decision"]
    print(f"\nRecommendation: {decision['recommendation']}")
    print(decision["rationale"])
    print(f"\nArtifacts: {output_dir}")


if __name__ == "__main__":
    main()

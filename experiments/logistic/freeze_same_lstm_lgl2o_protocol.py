"""Freeze and validate the final same-LSTM logistic test protocol."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_ROOT = Path("outputs/logistic/lgl2o_same_lstm_fixed_features")
DEFAULT_BENCHMARK = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
)
DEFAULT_DATA = Path("outputs/datasets/mnist")
DEFAULT_FEATURE_SCALES = DEFAULT_BENCHMARK / "feature_scales_train24_h160_q95.json"
DEFAULT_OUTPUT = Path(
    "outputs/logistic/frozen_protocols/logistic_same_lstm_lgl2o_test_v1.json"
)
AGGREGATE_SUMMARY = Path("lambda_3e-3_same_lstm_lgl2o/summary.json")
THRESHOLDS = (2e-1, 1e-1, 7.5e-2, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-scales", type=Path, default=DEFAULT_FEATURE_SCALES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def _absolute(path: Path) -> Path:
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _relative(path: Path) -> str:
    absolute = _absolute(path).resolve()
    try:
        return str(absolute.relative_to(REPOSITORY_ROOT.resolve()))
    except ValueError as error:
        raise ValueError(f"Frozen artifacts must be inside the repository: {path}") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: Path, *, role: str) -> dict[str, Any]:
    absolute = _absolute(path)
    if not absolute.is_file():
        raise FileNotFoundError(f"Missing frozen artifact: {absolute}")
    return {
        "path": _relative(absolute),
        "role": role,
        "bytes": absolute.stat().st_size,
        "sha256": _sha256(absolute),
    }


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _git_metadata() -> dict[str, Any]:
    commit = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain"),
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "commit": commit,
        "working_tree_clean": not status,
        "working_tree_entry_count": len(status),
        "note": (
            "Per-file SHA-256 hashes below are authoritative because the working "
            "tree contains uncommitted experiment infrastructure."
        ),
    }


def _checkpoint_protocol(path: Path, *, expected_mode: str) -> dict[str, Any]:
    checkpoint = torch.load(_absolute(path), weights_only=False, map_location="cpu")
    config = checkpoint["experiment_config"]
    model = config["model"]
    mode = model.get("envelope_mode", "exponential")
    if mode != expected_mode:
        raise ValueError(f"Expected {expected_mode} checkpoint, found {mode}: {path}")
    normalization = model.get(
        "feature_normalization", {"mode": "legacy_per_task_infinity"}
    )
    if normalization.get("mode") != "fixed_training_nag_quantile":
        raise ValueError(f"Checkpoint does not use frozen feature scales: {path}")
    return {
        "epoch": int(checkpoint["epoch"]),
        "model": {
            "class": model["class"],
            "hidden_size": int(model["hidden_size"]),
            "envelope_mode": mode,
            "gamma": model.get("gamma"),
            "initial_coefficients": model["initial_coefficients"],
            "learn_initial_state": bool(model["learn_initial_state"]),
            "feature_normalization": {
                "mode": normalization["mode"],
                "scales": normalization["scales"],
            },
        },
        "task": {
            "rollout_horizon": int(config["task"]["rollout_horizon"]),
            "l2_regularization": float(config["task"]["l2_regularization"]),
            "smoothness": float(config["task"]["smoothness"]),
            "train_indices": config["task"]["train_indices"],
            "validation_indices": config["task"]["validation_indices"],
        },
        "meta_loss": config["meta_loss"],
        "training": config["training"],
        "seeds": config["seeds"],
    }


def _test_command(
    *,
    constant_checkpoint: str,
    decaying_checkpoint: str,
    benchmark_dir: str,
    data_dir: str,
    output_dir: str,
    horizon: int,
    threads: int,
) -> list[str]:
    return [
        ".venv/bin/python",
        "-m",
        "experiments.logistic.evaluate_same_lstm_lgl2o",
        "--checkpoint",
        constant_checkpoint,
        "--decaying-checkpoint",
        decaying_checkpoint,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--output-dir",
        output_dir,
        "--split",
        "test",
        "--horizon",
        str(horizon),
        "--threads",
        str(threads),
    ]


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if args.threads <= 0:
        raise ValueError("threads must be positive.")
    run_root = _absolute(args.run_root)
    benchmark_dir = _absolute(args.benchmark_dir)
    data_dir = _absolute(args.data_dir)
    feature_scales = _absolute(args.feature_scales)
    aggregate_summary_path = run_root / AGGREGATE_SUMMARY
    with aggregate_summary_path.open() as stream:
        run_summary = json.load(stream)
    if run_summary.get("test_split_used") is not False:
        raise ValueError("Training-run summary indicates prior test use.")
    for record in run_summary["seed_runs"]:
        evaluation = record["evaluation"]
        if evaluation["split"] != "validation" or evaluation["test_split_used"]:
            raise ValueError("A source seed run is not validation-only.")
    forbidden_test_outputs = [
        path
        for path in run_root.rglob("*")
        if path.name in {"test_lgl2o", "publication_test"}
    ]
    if forbidden_test_outputs:
        raise ValueError(
            "Test-output directories already exist: "
            + ", ".join(str(path) for path in forbidden_test_outputs)
        )
    with (benchmark_dir / "summary.json").open() as stream:
        benchmark = json.load(stream)
    with feature_scales.open() as stream:
        scale_payload = json.load(stream)
    test_tasks = [
        {"index": int(task["index"]), "identifier": task["identifier"]}
        for task in benchmark["splits"]["test"]
    ]
    horizon = int(run_summary["protocol"]["evaluation_horizon"])
    benchmark_relative = _relative(benchmark_dir)
    data_relative = _relative(data_dir)
    seed_protocols = []
    integrity_files = []
    common_normalization = None
    for record in run_summary["seed_runs"]:
        seed = int(record["model_seed"])
        constant_checkpoint = Path(record["stage2_checkpoint"])
        decaying_checkpoint = Path(record["evaluation"]["decaying_checkpoint"])
        constant_protocol = _checkpoint_protocol(
            constant_checkpoint, expected_mode="constant"
        )
        decaying_protocol = _checkpoint_protocol(
            decaying_checkpoint, expected_mode="exponential"
        )
        constant_normalization = constant_protocol["model"]["feature_normalization"]
        decaying_normalization = decaying_protocol["model"]["feature_normalization"]
        if constant_normalization != decaying_normalization:
            raise ValueError(f"Seed {seed} has mismatched feature normalization.")
        if common_normalization is None:
            common_normalization = constant_normalization
        elif common_normalization != constant_normalization:
            raise ValueError("Feature normalization differs across training seeds.")
        if constant_normalization["scales"] != scale_payload["scales"]:
            raise ValueError("Checkpoint scales do not match the scale artifact.")
        constant_relative = _relative(constant_checkpoint)
        decaying_relative = _relative(decaying_checkpoint)
        test_output = _relative(
            _absolute(constant_checkpoint).parent / "test_lgl2o"
        )
        integrity_files.extend(
            (
                _file_record(constant_checkpoint, role=f"constant_checkpoint_seed_{seed}"),
                _file_record(decaying_checkpoint, role=f"decaying_checkpoint_seed_{seed}"),
            )
        )
        seed_protocols.append(
            {
                "model_seed": seed,
                "dataloader_seed": int(record["dataloader_seed"]),
                "constant_checkpoint": constant_relative,
                "decaying_checkpoint": decaying_relative,
                "test_output_directory": test_output,
                "constant_checkpoint_protocol": constant_protocol,
                "decaying_checkpoint_protocol": decaying_protocol,
                "test_command": _test_command(
                    constant_checkpoint=constant_relative,
                    decaying_checkpoint=decaying_relative,
                    benchmark_dir=benchmark_relative,
                    data_dir=data_relative,
                    output_dir=test_output,
                    horizon=horizon,
                    threads=args.threads,
                ),
            }
        )
    source_paths = (
        Path("experiments/logistic/evaluate_same_lstm_lgl2o.py"),
        Path("experiments/logistic/aggregate_same_lstm_lgl2o.py"),
        Path("experiments/logistic/freeze_same_lstm_lgl2o_protocol.py"),
        Path("l2o/models/recurrent_update.py"),
        Path("l2o/rollouts/logistic_nag.py"),
        Path("l2o/rollouts/logistic_lgl2o.py"),
        Path("l2o/tasks/logistic_regression.py"),
    )
    for path in source_paths:
        integrity_files.append(_file_record(path, role="evaluation_source"))
    provenance_paths = (
        (benchmark_dir / "summary.json", "benchmark_split_manifest"),
        (benchmark_dir / "oracles.pt", "held_out_objective_oracles"),
        (feature_scales, "training_only_feature_scales"),
        (
            benchmark_dir / "training_oracles_24" / "oracles.pt",
            "training_objective_oracles",
        ),
        (data_dir / "train-images-idx3-ubyte.gz", "mnist_images"),
        (data_dir / "train-labels-idx1-ubyte.gz", "mnist_labels"),
        (aggregate_summary_path, "validation_protocol_summary"),
    )
    for path, role in provenance_paths:
        integrity_files.append(_file_record(path, role=role))
    integrity_files.sort(key=lambda item: item["path"])
    test_aggregate_command = [
        ".venv/bin/python",
        "-m",
        "experiments.run",
        "logistic-lgl2o-aggregate",
        "--run-root",
        _relative(run_root),
        "--split",
        "test",
    ]
    return {
        "schema_version": 1,
        "protocol_id": "logistic_same_lstm_lgl2o_test_v1",
        "status": "frozen_before_test_evaluation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_policy": {
            "test_performance_consulted_before_freeze": False,
            "evidence": (
                "All source summaries are validation-only and no declared test-output "
                "directory existed when this manifest was created."
            ),
            "post_test_rule": (
                "Report the frozen results without checkpoint selection or tuning. "
                "Any later protocol change must receive a new version and must state "
                "that test v1 has already been observed."
            ),
        },
        "repository": _git_metadata(),
        "benchmark": {
            "directory": benchmark_relative,
            "data_directory": data_relative,
            "description": benchmark["task_family"]["description"],
            "number_of_tasks": int(benchmark["task_family"]["number_of_tasks"]),
            "dimension": int(benchmark["task_family"]["dimension"]),
            "l2_regularization": float(
                benchmark["task_family"]["l2_regularization"]
            ),
            "strong_convexity": float(
                benchmark["spectral_constants"]["strong_convexity"]
            ),
            "smoothness": float(benchmark["spectral_constants"]["smoothness"]),
            "split_seed": int(benchmark["splits"]["seed"]),
            "split_sizes": {
                name: len(benchmark["splits"][name])
                for name in ("train", "validation", "test")
            },
            "test_task_metadata": test_tasks,
            "test_task_metadata_sha256": _canonical_hash(test_tasks),
        },
        "training_protocol": run_summary["protocol"],
        "feature_normalization": common_normalization,
        "evaluation_protocol": {
            "split": "test",
            "number_of_tasks": len(test_tasks),
            "horizon": horizon,
            "threads": args.threads,
            "initialization": "zero parameter vector for every method and task",
            "methods": {
                "gd": "gradient descent with fixed step 1/L",
                "nag": "NAG with step 1/L and theoretical strongly-convex momentum",
                "decaying": "learned NAG with the frozen exponential envelope",
                "unguarded": "same constant-magnitude LSTM proposal without a guard",
                "guarded": (
                    "the constant-magnitude proposal with the deterministic exact-loss "
                    "LGL2O guard and gradient-descent fallback"
                ),
            },
            "normalized_gap": "max(f_k - f_star, 0) / (f_0 - f_star)",
            "thresholds": list(THRESHOLDS),
            "threshold_statistic": (
                "first iteration at which the mean normalized gap over test tasks "
                "is at or below the threshold, computed separately per training seed"
            ),
            "guard_tie_break": "strict comparison; ties select the GD fallback",
        },
        "reporting_protocol": {
            "curve_center": (
                "mean over the 19 paired test tasks within seed, followed by mean "
                "over the three training seeds"
            ),
            "curve_uncertainty": (
                "min-max across the three training-seed task means"
            ),
            "threshold_table": (
                "mean plus/minus sample standard deviation across the three per-seed "
                "hitting times"
            ),
            "non_reached_label": f">{horizon}",
            "primary_artifacts": "test aggregate figure and threshold table",
        },
        "seed_runs": seed_protocols,
        "commands": {
            "test_evaluations": [item["test_command"] for item in seed_protocols],
            "test_aggregation": test_aggregate_command,
        },
        "integrity": {
            "hash_algorithm": "sha256",
            "files": integrity_files,
        },
    }


def validate_manifest(path: Path) -> dict[str, Any]:
    absolute = _absolute(path)
    sidecar = absolute.with_suffix(absolute.suffix + ".sha256")
    if not absolute.is_file() or not sidecar.is_file():
        raise FileNotFoundError("Manifest or SHA-256 sidecar is missing.")
    expected_manifest_hash = sidecar.read_text().split()[0]
    actual_manifest_hash = _sha256(absolute)
    if actual_manifest_hash != expected_manifest_hash:
        raise ValueError("Frozen manifest hash does not match its sidecar.")
    with absolute.open() as stream:
        manifest = json.load(stream)
    failures = []
    for record in manifest["integrity"]["files"]:
        artifact = _absolute(Path(record["path"]))
        if not artifact.is_file():
            failures.append(f"missing: {record['path']}")
            continue
        actual_hash = _sha256(artifact)
        if actual_hash != record["sha256"]:
            failures.append(f"hash changed: {record['path']}")
        if artifact.stat().st_size != int(record["bytes"]):
            failures.append(f"size changed: {record['path']}")
    if failures:
        raise ValueError("Frozen protocol validation failed: " + "; ".join(failures))
    print(
        f"Validated {len(manifest['integrity']['files'])} frozen files and manifest "
        f"SHA-256 {actual_manifest_hash}.",
        flush=True,
    )
    return manifest


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.validate_only:
        return validate_manifest(args.output)
    output = _absolute(args.output)
    sidecar = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or sidecar.exists():
        raise FileExistsError(
            f"Frozen protocol already exists: {output}. Refusing to overwrite it."
        )
    manifest = build_manifest(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_hash = _sha256(output)
    sidecar.write_text(f"{manifest_hash}  {output.name}\n")
    validate_manifest(args.output)
    print(f"Frozen protocol: {output}", flush=True)
    print(f"Manifest SHA-256: {manifest_hash}", flush=True)
    return manifest


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

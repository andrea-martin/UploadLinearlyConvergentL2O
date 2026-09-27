"""Single command surface for training, evaluation, and repository checks."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NAG_RUN = Path("outputs/nag_smoke/seed_101")
DEFAULT_MPC_RUN = Path("outputs/mpc_smoke/seed_201")
DEFAULT_QUADCOPTER_LEARNING_RUN = Path(
    "outputs/mpc_quadcopter/learning_smoke/seed_81001"
)
DEFAULT_QUADCOPTER_COLD_START_RUN = Path(
    "outputs/mpc_quadcopter/cold_start_medium/seed_82001"
)
DEFAULT_QUADCOPTER_ROLLOUT_DATA = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_pilot/seed_83001"
)
DEFAULT_QUADCOPTER_ROLLOUT_LEARNING_RUN = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_learning_smoke/seed_86001"
)
DEFAULT_QUADCOPTER_ROLLOUT_CONFIRM_DATA = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_confirm/seed_83001"
)
DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT = Path(
    "outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256"
)
DEFAULT_QUADCOPTER_FISTA_RUN = Path(
    "outputs/mpc_quadcopter/learned_fista/seed_86001"
)
DEFAULT_MPC_OSQP_RESIDUAL_RUN = Path(
    "outputs/mpc_osqp_residual/smoke_seed_97001"
)
DEFAULT_MPC_OSQP_RESIDUAL_MULTIBUDGET_RUN = Path(
    "outputs/mpc_osqp_residual/multibudget_seed_97001"
)
DEFAULT_MPC_OSQP_RAW_PRIMAL_RUN = Path(
    "outputs/mpc_osqp_residual/raw_primal_smoke_seed_98001"
)
DEFAULT_MPC_OSQP_RECURRENT_RUN = Path(
    "outputs/mpc_osqp_residual/per_iteration_smoke_seed_99001"
)
DEFAULT_MPC_OSQP_RECURRENT_CLOSED_LOOP_RUN = Path(
    "outputs/mpc_osqp_residual/closed_loop_gamma97_seed_99401"
)
DEFAULT_MPC_OSQP_RECURRENT_CHECKPOINT = Path(
    "outputs/mpc_osqp_residual/recurrent_rho3_h200_gamma97_seed_99001/best.pt"
)
DEFAULT_LOGISTIC_COST_RUN = Path(
    "outputs/logistic/mnist_even_odd_gradient_cost"
)
DEFAULT_LOGISTIC_PARTITION_RUN = Path(
    "outputs/logistic/mnist_partition_benchmark/seed_92001"
)
DEFAULT_LOGISTIC_REGULARIZATION_RUN = Path(
    "outputs/logistic/mnist_regularization_sweep/seed_92001"
)
DEFAULT_LOGISTIC_LEARNING_RUN = Path(
    "outputs/logistic/mnist_partition_learning_smoke/horizon40_seed_93001"
)
DEFAULT_LOGISTIC_FEATURE_SCALES = Path(
    "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/"
    "feature_scales_train24_h160_q95.json"
)

COMMAND_DESCRIPTIONS = {
    "test": "Run the complete unittest suite.",
    "logistic-gradient-cost": (
        "Benchmark full-batch logistic gradients against recurrent-update cost."
    ),
    "logistic-prepare-tasks": (
        "Prepare balanced MNIST task splits and held-out reference solutions."
    ),
    "logistic-prepare-training-oracles": (
        "Prepare high-accuracy references for a fixed training-task prefix."
    ),
    "logistic-prepare-feature-scales": (
        "Calibrate fixed optimizer-input scales on training-only NAG trajectories."
    ),
    "logistic-temporal-gradient-diagnostic": (
        "Measure how individual rollout iterations drive the meta-gradient."
    ),
    "logistic-regularization-sweep": (
        "Profile NAG difficulty across L2 strengths on training tasks only."
    ),
    "logistic-smoke-train": (
        "Train a decaying recurrent perturbation over full-batch logistic NAG."
    ),
    "logistic-smoke-evaluate": (
        "Compare a logistic smoke checkpoint against exact NAG on validation."
    ),
    "logistic-smoke-all": "Train and evaluate the logistic learned-NAG smoke run.",
    "logistic-multiseed": (
        "Train and aggregate logistic learned NAG across training seeds."
    ),
    "logistic-two-stage-multiseed": (
        "Run the frozen full-trajectory and late-window protocol across seeds."
    ),
    "logistic-confirm": (
        "Audit and confirm the frozen two-stage protocol before opening test data."
    ),
    "logistic-lgl2o-train": (
        "Train the unguarded coordinatewise learned optimizer used by LGL2O."
    ),
    "logistic-lgl2o-evaluate": (
        "Evaluate deterministic loss-guarded L2O on held-out logistic tasks."
    ),
    "logistic-lgl2o-all": "Train and validate the faithful logistic LGL2O pipeline.",
    "logistic-lgl2o-same-lstm": (
        "Train nondecaying learned NAG and evaluate the exact LGL2O guard."
    ),
    "logistic-lgl2o-aggregate": (
        "Create validation-only multi-seed LGL2O publication artifacts."
    ),
    "logistic-aggregate-frozen-test": (
        "Recreate frozen test artifacts from already-saved raw trajectories."
    ),
    "logistic-freeze-test-protocol": (
        "Freeze or validate the final logistic same-LSTM test protocol."
    ),
    "logistic-runtime": (
        "Benchmark batch-one NAG and learned-NAG time to target tolerances."
    ),
    "nag-smoke-train": "Train the corrected small NAG experiment.",
    "nag-smoke-evaluate": "Evaluate NAG and augmented NAG on unseen tasks.",
    "nag-smoke-all": "Train and evaluate the NAG smoke experiment.",
    "mpc-smoke-train": "Train the corrected open-loop MPC smoke experiment.",
    "mpc-quadcopter-baselines": (
        "Validate the 12-state quadcopter QP with PGD, FISTA, and OSQP."
    ),
    "mpc-quadcopter-profile": (
        "Profile PGD and FISTA on fixed quadcopter task splits."
    ),
    "mpc-quadcopter-learn-train": (
        "Train bounded learned perturbations over quadcopter PGD."
    ),
    "mpc-quadcopter-learn-evaluate": (
        "Evaluate learned PGD against PGD and FISTA."
    ),
    "mpc-quadcopter-learn-all": (
        "Train and evaluate the quadcopter learned-PGD smoke run."
    ),
    "mpc-quadcopter-cold-train": (
        "Train the medium cold-start quadcopter learned optimizer."
    ),
    "mpc-quadcopter-cold-evaluate": (
        "Evaluate the medium cold-start run on validation tasks."
    ),
    "mpc-quadcopter-cold-all": (
        "Train and evaluate the medium cold-start quadcopter run."
    ),
    "mpc-quadcopter-cold-sweep": (
        "Evaluate one cold-start checkpoint over paired validation spreads."
    ),
    "mpc-quadcopter-cold-multiseed": (
        "Train and evaluate paired cold-start runs across training seeds."
    ),
    "mpc-quadcopter-trajectory-closed-loop": (
        "Evaluate fixed-budget solvers on paired quadcopter trajectories."
    ),
    "mpc-quadcopter-reference-ablation": (
        "Compare constant/smooth yaw/pose references with paired trials."
    ),
    "mpc-quadcopter-generate-rollout-data": (
        "Generate episode-disjoint constant-yaw QPs from OSQP rollouts."
    ),
    "mpc-quadcopter-rollout-smoke-train": (
        "Train scale-aware learned PGD on OSQP rollout QPs."
    ),
    "mpc-quadcopter-rollout-smoke-evaluate": (
        "Evaluate rollout-trained PGD by phase and in paired closed loop."
    ),
    "mpc-quadcopter-rollout-smoke-all": (
        "Train and evaluate the scale-aware rollout smoke experiment."
    ),
    "mpc-quadcopter-rollout-multiseed": (
        "Train and validate rollout-distributed models across seeds."
    ),
    "mpc-quadcopter-nondecaying-train": (
        "Train the matching nondecaying MPC proposal for LGL2O comparison."
    ),
    "mpc-quadcopter-lgl2o-compare": (
        "Paired QP and closed-loop validation of PGD, ours, AugL2O, and LGL2O."
    ),
    "mpc-quadcopter-fista-train": (
        "Train a decaying per-iteration correction to standard FISTA."
    ),
    "mpc-quadcopter-fista-evaluate": (
        "Validate learned FISTA against fixed PGD and FISTA in paired MPC."
    ),
    "mpc-quadcopter-rollout-shift": (
        "Diagnose paired closed-loop QP shift from OSQP training rollouts."
    ),
    "mpc-quadcopter-rollout-shift-association": (
        "Test episode-aware associations between QP shift and performance."
    ),
    "mpc-quadcopter-rollout-training-audit": (
        "Audit multiseed training/validation histories and checkpoint selection."
    ),
    "mpc-quadcopter-trajectory-visualize": (
        "Plot paired 3D quadcopter trajectories from saved validation traces."
    ),
    "mpc-quadcopter-online-timing": (
        "Benchmark batch-size-one MPC quality against measured CPU solve time."
    ),
    "mpc-quadcopter-test-runtime": (
        "Compare paired held-out closed-loop cost against measured solve time."
    ),
    "mpc-osqp-residual-smoke": (
        "Train a one-shot correction to truncated soft-constrained OSQP."
    ),
    "mpc-osqp-residual-multibudget": (
        "Train one decaying soft-MPC OSQP residual across iteration budgets."
    ),
    "mpc-osqp-raw-primal-smoke": (
        "Learn a vanishing correction to raw potentially infeasible OSQP iterates."
    ),
    "mpc-osqp-recurrent-smoke": (
        "Train a vanishing correction inside every explicit OSQP/ADMM iteration."
    ),
    "mpc-osqp-recurrent-closed-loop": (
        "Compare fixed-rho and learned ADMM in paired soft-MPC closed loops."
    ),
    "mpc-open-loop": "Evaluate PGD and augmented PGD on unseen MPC QPs.",
    "mpc-closed-loop": "Run paired-disturbance closed-loop MPC evaluation.",
    "mpc-smoke-all": "Train and run both MPC smoke evaluations.",
    "smoke-all": "Run the complete NAG and MPC smoke pipelines.",
}


def _python_module(module: str, *arguments: object) -> list[str]:
    return [sys.executable, "-m", module, *(str(value) for value in arguments)]


def logistic_gradient_cost_command(
    output_dir: Path,
    *,
    data_dir: Path,
    sample_sizes: str,
    hidden_size: int,
    repetitions: int,
    warmup_repetitions: int,
    verification_iterations: int,
    threads: int,
    download: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.benchmark_gradient_cost",
        "--output-dir",
        output_dir,
        "--data-dir",
        data_dir,
        "--sample-sizes",
        sample_sizes,
        "--hidden-size",
        hidden_size,
        "--repetitions",
        repetitions,
        "--warmup-repetitions",
        warmup_repetitions,
        "--verification-iterations",
        verification_iterations,
        "--threads",
        threads,
    )
    command.append("--download" if download else "--no-download")
    return command


def logistic_prepare_tasks_command(
    output_dir: Path,
    *,
    data_dir: Path,
    sample_count: int,
    l2_regularization: float,
    split_seed: int,
    oracle_splits: str,
    threads: int,
    download: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.prepare_mnist_partition_benchmark",
        "--output-dir",
        output_dir,
        "--data-dir",
        data_dir,
        "--sample-count",
        sample_count,
        "--l2-regularization",
        l2_regularization,
        "--split-seed",
        split_seed,
        "--oracle-splits",
        oracle_splits,
        "--threads",
        threads,
    )
    command.append("--download" if download else "--no-download")
    return command


def logistic_prepare_training_oracles_command(
    output_dir: Path | None,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    training_tasks: int,
    oracle_max_iterations: int,
    oracle_gradient_tolerance: float,
    threads: int,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.prepare_training_oracles",
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--training-tasks",
        training_tasks,
        "--oracle-max-iterations",
        oracle_max_iterations,
        "--oracle-gradient-tolerance",
        oracle_gradient_tolerance,
        "--threads",
        threads,
    )
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def logistic_prepare_feature_scales_command(
    output: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    train_task_limit: int,
    horizon: int,
    quantile: float,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.logistic.prepare_feature_scales",
        "--output",
        output,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--train-task-limit",
        train_task_limit,
        "--horizon",
        horizon,
        "--quantile",
        quantile,
        "--threads",
        threads,
    )


def logistic_temporal_gradient_diagnostic_command(
    checkpoint: Path,
    *,
    benchmark_dir: Path | None,
    data_dir: Path | None,
    output_dir: Path | None,
    iterations: str,
    tasks: int,
    threads: int,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.diagnose_temporal_meta_gradients",
        "--checkpoint",
        checkpoint,
        "--iterations",
        iterations,
        "--tasks",
        tasks,
        "--threads",
        threads,
    )
    for option, value in (
        ("--benchmark-dir", benchmark_dir),
        ("--data-dir", data_dir),
        ("--output-dir", output_dir),
    ):
        if value is not None:
            command.extend([option, str(value)])
    return command


def logistic_regularization_sweep_command(
    output_dir: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    regularizations: str,
    budgets: str,
    training_tasks: int,
    threads: int,
    download: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.profile_regularization_sweep",
        "--output-dir",
        output_dir,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--regularizations",
        regularizations,
        "--budgets",
        budgets,
        "--training-tasks",
        training_tasks,
        "--threads",
        threads,
    )
    command.append("--download" if download else "--no-download")
    return command


def logistic_smoke_train_command(
    run_dir: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    epochs: int,
    horizon: int,
    batch_size: int,
    train_task_limit: int,
    validation_task_limit: int,
    resume: bool,
    initialize_from: Path | None = None,
    learning_rate: float = 3e-3,
    loss_mode: str = "relative-objective",
    training_oracles: Path | None = None,
    terminal_gap_weight: float = 0.0,
    loss_start_iteration: int = 1,
    feature_scales: Path | None = None,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.train_partition_smoke",
        "--output-dir",
        run_dir,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--epochs",
        epochs,
        "--horizon",
        horizon,
        "--batch-size",
        batch_size,
        "--train-task-limit",
        train_task_limit,
        "--validation-task-limit",
        validation_task_limit,
        "--learning-rate",
        learning_rate,
    )
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    if initialize_from is not None:
        command.extend(["--initialize-from", str(initialize_from)])
    if loss_mode != "relative-objective":
        command.extend(["--loss-mode", loss_mode])
    if training_oracles is not None:
        command.extend(["--training-oracles", str(training_oracles)])
    if terminal_gap_weight != 0:
        command.extend(["--terminal-gap-weight", str(terminal_gap_weight)])
    if loss_start_iteration != 1:
        command.extend(["--loss-start-iteration", str(loss_start_iteration)])
    if feature_scales is not None:
        command.extend(["--feature-scales", str(feature_scales)])
    return command


def logistic_smoke_evaluate_command(
    run_dir: Path,
    *,
    horizon: int,
    split: str = "validation",
) -> list[str]:
    return _python_module(
        "experiments.logistic.evaluate_partition_smoke",
        "--checkpoint",
        run_dir / "best.pt",
        "--horizon",
        horizon,
        "--split",
        split,
    )


def logistic_multiseed_command(
    output_root: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    model_seeds: str,
    epochs: int,
    training_horizon: int,
    evaluation_horizon: int,
    reuse_existing: bool,
) -> list[str]:
    return _python_module(
        "experiments.logistic.run_partition_multiseed",
        "--output-root",
        output_root,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--model-seeds",
        model_seeds,
        "--epochs",
        epochs,
        "--training-horizon",
        training_horizon,
        "--evaluation-horizon",
        evaluation_horizon,
        "--reuse-existing" if reuse_existing else "--no-reuse-existing",
    )


def logistic_two_stage_multiseed_command(
    output_root: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    training_oracles: Path | None,
    model_seeds: str,
    reuse_existing: bool,
    feature_scales: Path | None = None,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.run_two_stage_multiseed",
        "--output-root",
        output_root,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--model-seeds",
        model_seeds,
        "--reuse-existing" if reuse_existing else "--no-reuse-existing",
    )
    if training_oracles is not None:
        command.extend(["--training-oracles", str(training_oracles)])
    if feature_scales is not None:
        command.extend(["--feature-scales", str(feature_scales)])
    return command


def logistic_confirmation_command(
    confirmation_root: Path,
    *,
    development_root: Path,
    benchmark_dir: Path,
    data_dir: Path,
    training_oracles: Path | None,
    model_seeds: str,
    clean_rerun_seeds: str,
    threads: int,
    reuse_existing: bool,
    evaluate_test: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.confirm_two_stage_protocol",
        "--confirmation-root",
        confirmation_root,
        "--development-root",
        development_root,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--model-seeds",
        model_seeds,
        "--clean-rerun-seeds",
        clean_rerun_seeds,
        "--threads",
        threads,
        "--reuse-existing" if reuse_existing else "--no-reuse-existing",
    )
    if training_oracles is not None:
        command.extend(["--training-oracles", str(training_oracles)])
    if evaluate_test:
        command.append("--evaluate-test")
    return command


def logistic_lgl2o_train_command(
    run_dir: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    training_oracles: Path | None,
    epochs: int,
    horizon: int,
    model_seed: int,
    dataloader_seed: int,
    threads: int,
    resume: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.train_lgl2o_base",
        "--output-dir",
        run_dir,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--epochs",
        epochs,
        "--horizon",
        horizon,
        "--model-seed",
        model_seed,
        "--dataloader-seed",
        dataloader_seed,
        "--threads",
        threads,
    )
    if training_oracles is not None:
        command.extend(["--training-oracles", str(training_oracles)])
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def logistic_lgl2o_evaluate_command(
    run_dir: Path,
    *,
    split: str,
    horizon: int,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.logistic.evaluate_lgl2o",
        "--checkpoint",
        run_dir / "best.pt",
        "--split",
        split,
        "--horizon",
        horizon,
        "--threads",
        threads,
    )


def logistic_same_lstm_lgl2o_command(
    output_root: Path,
    *,
    benchmark_dir: Path,
    data_dir: Path,
    training_oracles: Path | None,
    feature_scales: Path | None = None,
    decaying_checkpoint: Path | None,
    decaying_root: Path | None = None,
    model_seeds: str,
    stage1_epochs: int,
    stage1_horizon: int,
    stage1_learning_rate: float = 3e-3,
    stage2_epochs: int,
    stage2_horizon: int,
    stage2_loss_start: int,
    stage2_learning_rate: float = 1e-3,
    terminal_gap_weight: float = 1.0,
    evaluation_horizon: int,
    batch_size: int = 2,
    train_task_limit: int = 24,
    validation_task_limit: int = 8,
    hidden_size: int = 32,
    initial_envelope: float = 0.02,
    threads: int,
    reuse_existing: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.run_same_lstm_lgl2o",
        "--output-root",
        output_root,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--model-seeds",
        model_seeds,
        "--stage1-epochs",
        stage1_epochs,
        "--stage1-horizon",
        stage1_horizon,
        "--stage1-learning-rate",
        stage1_learning_rate,
        "--stage2-epochs",
        stage2_epochs,
        "--stage2-horizon",
        stage2_horizon,
        "--stage2-loss-start",
        stage2_loss_start,
        "--stage2-learning-rate",
        stage2_learning_rate,
        "--terminal-gap-weight",
        terminal_gap_weight,
        "--evaluation-horizon",
        evaluation_horizon,
        "--batch-size",
        batch_size,
        "--train-task-limit",
        train_task_limit,
        "--validation-task-limit",
        validation_task_limit,
        "--hidden-size",
        hidden_size,
        "--initial-envelope",
        initial_envelope,
        "--threads",
        threads,
        "--reuse-existing" if reuse_existing else "--no-reuse-existing",
    )
    if training_oracles is not None:
        command.extend(["--training-oracles", str(training_oracles)])
    if feature_scales is not None:
        command.extend(["--feature-scales", str(feature_scales)])
    if decaying_checkpoint is not None:
        command.extend(["--decaying-checkpoint", str(decaying_checkpoint)])
    if decaying_root is not None:
        command.extend(["--decaying-root", str(decaying_root)])
    return command


def logistic_same_lstm_lgl2o_aggregate_command(
    run_root: Path,
    *,
    aggregate_summary: Path | None,
    output_dir: Path | None,
    split: str,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.aggregate_same_lstm_lgl2o",
        "--run-root",
        run_root,
        "--split",
        split,
    )
    if aggregate_summary is not None:
        command.extend(["--aggregate-summary", str(aggregate_summary)])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def logistic_frozen_test_aggregate_command(
    run_root: Path,
    *,
    source_summary: Path | None,
    output_dir: Path | None,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.aggregate_frozen_test_results",
        "--run-root",
        run_root,
    )
    if source_summary is not None:
        command.extend(["--source-summary", str(source_summary)])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def logistic_freeze_test_protocol_command(
    output: Path,
    *,
    run_root: Path,
    benchmark_dir: Path,
    data_dir: Path,
    feature_scales: Path,
    threads: int,
    validate_only: bool,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.freeze_same_lstm_lgl2o_protocol",
        "--output",
        output,
        "--run-root",
        run_root,
        "--benchmark-dir",
        benchmark_dir,
        "--data-dir",
        data_dir,
        "--feature-scales",
        feature_scales,
        "--threads",
        threads,
    )
    if validate_only:
        command.append("--validate-only")
    return command


def logistic_runtime_command(
    checkpoint: Path,
    *,
    evaluation_summary: Path | None,
    output_dir: Path | None,
    tasks: int,
    timing_horizon: int,
    repetitions: int,
    threads: int,
) -> list[str]:
    command = _python_module(
        "experiments.logistic.benchmark_partition_runtime",
        "--checkpoint",
        checkpoint,
        "--tasks",
        tasks,
        "--timing-horizon",
        timing_horizon,
        "--repetitions",
        repetitions,
        "--threads",
        threads,
    )
    if evaluation_summary is not None:
        command.extend(["--evaluation-summary", str(evaluation_summary)])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def nag_train_command(
    run_dir: Path,
    *,
    epochs: int,
    resume: bool,
) -> list[str]:
    command = _python_module(
        "experiments.nag.train_smoke",
        "--output-dir",
        run_dir,
        "--epochs",
        epochs,
    )
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def nag_evaluate_command(
    run_dir: Path,
    *,
    horizon: int | None,
) -> list[str]:
    command = _python_module(
        "experiments.nag.evaluate_smoke",
        "--checkpoint",
        run_dir / "best.pt",
    )
    if horizon is not None:
        command.extend(["--horizon", str(horizon)])
    return command


def mpc_train_command(
    run_dir: Path,
    *,
    epochs: int,
    resume: bool,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.train_smoke",
        "--output-dir",
        run_dir,
        "--epochs",
        epochs,
    )
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def mpc_quadcopter_baselines_command(
    output_dir: Path,
    *,
    prediction_horizon: int,
    iterations: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc.compare_quadcopter_solvers",
        "--output-dir",
        output_dir,
        "--prediction-horizon",
        prediction_horizon,
        "--iterations",
        iterations,
    )


def mpc_quadcopter_profile_command(
    output_dir: Path,
    *,
    prediction_horizon: int,
    train_size: int,
    validation_size: int,
    test_size: int,
    train_spread: float,
    validation_spread: float,
    test_spread: float,
    evaluation_split: str,
    budgets: str,
) -> list[str]:
    return _python_module(
        "experiments.mpc.profile_quadcopter_distribution",
        "--output-dir",
        output_dir,
        "--prediction-horizon",
        prediction_horizon,
        "--train-size",
        train_size,
        "--validation-size",
        validation_size,
        "--test-size",
        test_size,
        "--train-spread",
        train_spread,
        "--validation-spread",
        validation_spread,
        "--test-spread",
        test_spread,
        "--evaluation-split",
        evaluation_split,
        "--budgets",
        budgets,
    )


def mpc_quadcopter_learn_train_command(
    run_dir: Path,
    *,
    epochs: int,
    resume: bool,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.train_quadcopter_smoke",
        "--output-dir",
        run_dir,
        "--epochs",
        epochs,
    )
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def mpc_quadcopter_learn_evaluate_command(
    run_dir: Path,
    *,
    evaluation_split: str,
    budgets: str,
) -> list[str]:
    return _python_module(
        "experiments.mpc.evaluate_quadcopter_learning",
        "--checkpoint",
        run_dir / "best.pt",
        "--evaluation-split",
        evaluation_split,
        "--budgets",
        budgets,
    )


def mpc_quadcopter_cold_train_command(
    run_dir: Path,
    *,
    epochs: int,
    resume: bool,
    seed_index: int = 0,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.train_quadcopter_cold_start",
        "--output-dir",
        run_dir,
        "--epochs",
        epochs,
        "--seed-index",
        seed_index,
    )
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def mpc_quadcopter_cold_sweep_command(
    run_dir: Path,
    *,
    spreads: str,
    task_seed: int,
    tasks: int,
    budgets: str,
) -> list[str]:
    return _python_module(
        "experiments.mpc.evaluate_quadcopter_spread_sweep",
        "--checkpoint",
        run_dir / "best.pt",
        "--output-dir",
        run_dir / "validation_spread_sweep",
        "--spreads",
        spreads,
        "--task-seed",
        task_seed,
        "--tasks",
        tasks,
        "--budgets",
        budgets,
    )


def mpc_quadcopter_cold_multiseed_command(
    output_root: Path,
    *,
    seed_indices: str,
    epochs: int,
    budgets: str,
    reuse_existing: bool,
) -> list[str]:
    return _python_module(
        "experiments.mpc.run_quadcopter_cold_start_multiseed",
        "--output-root",
        output_root,
        "--seed-indices",
        seed_indices,
        "--epochs",
        epochs,
        "--budgets",
        budgets,
        "--reuse-existing" if reuse_existing else "--no-reuse-existing",
    )


def mpc_quadcopter_trajectory_closed_loop_command(
    run_dir: Path,
    *,
    budgets: str,
    trials: int,
    control_horizon: int,
    warm_start: bool,
) -> list[str]:
    return _python_module(
        "experiments.mpc.evaluate_quadcopter_closed_loop",
        "--checkpoint",
        run_dir / "best.pt",
        "--budgets",
        budgets,
        "--trials",
        trials,
        "--control-horizon",
        control_horizon,
        "--warm-start" if warm_start else "--no-warm-start",
    )


def mpc_quadcopter_reference_ablation_command(
    run_dir: Path,
    *,
    budgets: str,
    trials: int,
    control_horizon: int,
    transition_steps: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc.evaluate_quadcopter_reference_ablation",
        "--checkpoint",
        run_dir / "best.pt",
        "--budgets",
        budgets,
        "--trials",
        trials,
        "--control-horizon",
        control_horizon,
        "--transition-steps",
        transition_steps,
    )


def mpc_quadcopter_generate_rollout_data_command(
    output_dir: Path,
    *,
    train_episodes: int,
    validation_episodes: int,
    test_episodes: int,
    control_horizon: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc.generate_quadcopter_rollout_dataset",
        "--output-dir",
        output_dir,
        "--train-episodes",
        train_episodes,
        "--validation-episodes",
        validation_episodes,
        "--test-episodes",
        test_episodes,
        "--control-horizon",
        control_horizon,
    )


def mpc_quadcopter_rollout_train_command(
    run_dir: Path,
    *,
    dataset_dir: Path,
    epochs: int,
    resume: bool,
    seed_index: int = 0,
    optimizer_horizon: int = 20,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.train_quadcopter_rollout_smoke",
        "--dataset-dir",
        dataset_dir,
        "--output-dir",
        run_dir,
        "--epochs",
        epochs,
        "--seed-index",
        seed_index,
        "--optimizer-horizon",
        optimizer_horizon,
    )
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def mpc_quadcopter_rollout_evaluate_command(
    run_dir: Path,
    *,
    evaluation_split: str,
    budgets: str,
) -> list[str]:
    return _python_module(
        "experiments.mpc.evaluate_quadcopter_rollout_smoke",
        "--checkpoint",
        run_dir / "best.pt",
        "--evaluation-split",
        evaluation_split,
        "--budgets",
        budgets,
    )


def mpc_quadcopter_rollout_multiseed_command(
    output_root: Path,
    *,
    dataset_dir: Path,
    seed_indices: str,
    epochs: int,
    budgets: str,
    reuse_existing: bool,
    optimizer_horizon: int = 20,
    train_only: bool = False,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.run_quadcopter_rollout_multiseed",
        "--dataset-dir",
        dataset_dir,
        "--output-root",
        output_root,
        "--seed-indices",
        seed_indices,
        "--epochs",
        epochs,
        "--optimizer-horizon",
        optimizer_horizon,
        "--budgets",
        budgets,
        "--reuse-existing" if reuse_existing else "--no-reuse-existing",
    )
    if train_only:
        command.append("--train-only")
    return command


def mpc_quadcopter_nondecaying_train_command(
    output_root: Path,
    *,
    dataset_dir: Path,
    seed_indices: str,
    epochs: int,
    optimizer_horizon: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc.train_quadcopter_nondecaying",
        "--dataset-dir", dataset_dir,
        "--output-root", output_root,
        "--seed-indices", seed_indices,
        "--epochs", epochs,
        "--optimizer-horizon", optimizer_horizon,
    )


def mpc_quadcopter_lgl2o_compare_command(args: argparse.Namespace) -> list[str]:
    command = _python_module(
        "experiments.mpc.evaluate_quadcopter_lgl2o_comparison",
        "--decaying-root", args.decaying_root,
        "--nondecaying-root", args.nondecaying_root,
        "--split", args.split,
        "--qp-budgets", args.qp_budgets,
        "--closed-loop-budgets", args.closed_loop_budgets,
        "--batch-size", args.batch_size,
        "--threads", args.threads,
        "--mode", args.mode,
    )
    if args.output_dir is not None:
        command.extend(["--output-dir", str(args.output_dir)])
    if args.episodes is not None:
        command.extend(["--episodes", str(args.episodes)])
    if args.control_horizon is not None:
        command.extend(["--control-horizon", str(args.control_horizon)])
    if args.resume:
        command.append("--resume")
    return command


def mpc_quadcopter_fista_train_command(
    run_dir: Path,
    *,
    dataset_dir: Path,
    epochs: int,
    training_horizon: int,
    gamma: float,
    late_stage_weight: float,
    batch_size: int,
    seed_index: int,
    train_episodes: int | None,
    validation_episodes: int | None,
    threads: int,
    resume: bool,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.train_quadcopter_fista",
        "--dataset-dir", dataset_dir,
        "--output-dir", run_dir,
        "--epochs", epochs,
        "--training-horizon", training_horizon,
        "--gamma", gamma,
        "--late-stage-weight", late_stage_weight,
        "--batch-size", batch_size,
        "--seed-index", seed_index,
        "--threads", threads,
    )
    if train_episodes is not None:
        command.extend(["--train-episodes", str(train_episodes)])
    if validation_episodes is not None:
        command.extend(["--validation-episodes", str(validation_episodes)])
    if resume:
        command.extend(["--resume", str(run_dir / "latest.pt")])
    return command


def mpc_quadcopter_fista_evaluate_command(
    run_dir: Path,
    *,
    output_dir: Path | None,
    budgets: str,
    episodes: int | None,
    control_steps: int | None,
    qp_batch_size: int,
    threads: int,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.evaluate_quadcopter_fista",
        "--checkpoint", run_dir / "best.pt",
        "--output-dir", output_dir or run_dir / "validation",
        "--budgets", budgets,
        "--qp-batch-size", qp_batch_size,
        "--threads", threads,
    )
    if episodes is not None:
        command.extend(["--episodes", str(episodes)])
    if control_steps is not None:
        command.extend(["--control-steps", str(control_steps)])
    return command


def mpc_quadcopter_rollout_shift_command(
    model_root: Path,
    *,
    dataset_dir: Path,
    output_dir: Path | None,
    evaluation_split: str,
    seed_indices: str,
    budgets: str,
    episodes: int | None,
    neighbors: int,
    bootstrap_replicates: int,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.diagnose_quadcopter_rollout_shift",
        "--dataset-dir",
        dataset_dir,
        "--model-root",
        model_root,
        "--evaluation-split",
        evaluation_split,
        "--seed-indices",
        seed_indices,
        "--budgets",
        budgets,
        "--neighbors",
        neighbors,
        "--bootstrap-replicates",
        bootstrap_replicates,
    )
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    if episodes is not None:
        command.extend(["--episodes", str(episodes)])
    return command


def mpc_quadcopter_rollout_shift_association_command(
    diagnostic_dir: Path,
    *,
    output_dir: Path | None,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.analyze_quadcopter_shift_association",
        "--diagnostic-dir",
        diagnostic_dir,
        "--bootstrap-replicates",
        bootstrap_replicates,
        "--bootstrap-seed",
        bootstrap_seed,
    )
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def mpc_quadcopter_rollout_training_audit_command(
    model_root: Path,
    *,
    output_dir: Path | None,
    seed_indices: str,
    recent_window: int,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.audit_quadcopter_rollout_training",
        "--model-root",
        model_root,
        "--seed-indices",
        seed_indices,
        "--recent-window",
        recent_window,
    )
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def mpc_quadcopter_trajectory_visualize_command(
    diagnostic_dir: Path,
    *,
    output_dir: Path | None,
    budgets: str,
    model_seed: int,
    challenge_quantile: float,
    challenge_budget: int,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.visualize_quadcopter_trajectories",
        "--diagnostic-dir",
        diagnostic_dir,
        "--budgets",
        budgets,
        "--model-seed",
        model_seed,
        "--challenge-quantile",
        challenge_quantile,
        "--challenge-budget",
        challenge_budget,
    )
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def mpc_quadcopter_online_timing_command(
    checkpoint: Path,
    *,
    dataset_dir: Path | None,
    output_dir: Path | None,
    baseline_budgets: str,
    learned_budgets: str,
    target_learned_budgets: str,
    qp_samples: int,
    repetitions: int,
    warmup_repetitions: int,
    closed_loop_episodes: int,
    control_horizon: int,
    initializations: str,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.benchmark_quadcopter_online_runtime",
        "--checkpoint",
        checkpoint,
        "--baseline-budgets",
        baseline_budgets,
        "--learned-budgets",
        learned_budgets,
        "--target-learned-budgets",
        target_learned_budgets,
        "--qp-samples",
        qp_samples,
        "--repetitions",
        repetitions,
        "--warmup-repetitions",
        warmup_repetitions,
        "--closed-loop-episodes",
        closed_loop_episodes,
        "--control-horizon",
        control_horizon,
        "--initializations",
        initializations,
    )
    if dataset_dir is not None:
        command.extend(["--dataset-dir", str(dataset_dir)])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def mpc_quadcopter_test_runtime_command(
    checkpoints: Sequence[Path],
    *,
    dataset_dir: Path | None,
    split: str,
    output_dir: Path | None,
    budgets: str,
    episodes: int | None,
    control_horizon: int | None,
    threads: int,
    warmup_steps: int,
    resume: bool,
    overwrite: bool,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.evaluate_quadcopter_test_closed_loop_runtime",
        "--checkpoints",
        *checkpoints,
        "--split",
        split,
        "--budgets",
        budgets,
        "--threads",
        threads,
        "--warmup-steps",
        warmup_steps,
    )
    if dataset_dir is not None:
        command.extend(["--dataset-dir", str(dataset_dir)])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    if episodes is not None:
        command.extend(["--episodes", str(episodes)])
    if control_horizon is not None:
        command.extend(["--control-horizon", str(control_horizon)])
    if resume:
        command.append("--resume")
    if overwrite:
        command.append("--overwrite")
    return command


def mpc_osqp_residual_smoke_command(
    output_dir: Path,
    *,
    prediction_horizon: int,
    truncated_iterations: int,
    train_tasks: int,
    validation_tasks: int,
    epochs: int,
    batch_size: int,
    hidden_dimension: int,
    learning_rate: float,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc_osqp_residual.run_smoke",
        "--output-dir",
        output_dir,
        "--prediction-horizon",
        prediction_horizon,
        "--truncated-iterations",
        truncated_iterations,
        "--train-tasks",
        train_tasks,
        "--validation-tasks",
        validation_tasks,
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--hidden-dimension",
        hidden_dimension,
        "--learning-rate",
        learning_rate,
        "--threads",
        threads,
    )


def mpc_osqp_residual_multibudget_command(
    output_dir: Path,
    *,
    training_budgets: str,
    evaluation_budgets: str,
    gamma: float,
    train_tasks: int,
    validation_tasks: int,
    epochs: int,
    batch_size: int,
    hidden_dimension: int,
    timing_repetitions: int,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc_osqp_residual.run_multibudget",
        "--output-dir",
        output_dir,
        "--training-budgets",
        training_budgets,
        "--evaluation-budgets",
        evaluation_budgets,
        "--gamma",
        gamma,
        "--train-tasks",
        train_tasks,
        "--validation-tasks",
        validation_tasks,
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--hidden-dimension",
        hidden_dimension,
        "--timing-repetitions",
        timing_repetitions,
        "--threads",
        threads,
    )


def mpc_osqp_raw_primal_smoke_command(
    output_dir: Path,
    *,
    training_budgets: str,
    evaluation_budgets: str,
    gamma: float,
    train_tasks: int,
    validation_tasks: int,
    epochs: int,
    batch_size: int,
    hidden_dimension: int,
    feasibility_weight: float,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc_osqp_residual.run_raw_primal_smoke",
        "--output-dir",
        output_dir,
        "--training-budgets",
        training_budgets,
        "--evaluation-budgets",
        evaluation_budgets,
        "--gamma",
        gamma,
        "--train-tasks",
        train_tasks,
        "--validation-tasks",
        validation_tasks,
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--hidden-dimension",
        hidden_dimension,
        "--feasibility-weight",
        feasibility_weight,
        "--threads",
        threads,
    )


def mpc_osqp_recurrent_smoke_command(
    output_dir: Path,
    *,
    prediction_horizon: int,
    training_horizon: int,
    evaluation_horizon: int,
    gamma: float,
    train_tasks: int,
    validation_tasks: int,
    epochs: int,
    batch_size: int,
    hidden_dimension: int,
    learning_rate: float,
    feasibility_weight: float,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc_osqp_residual.run_recurrent_smoke",
        "--output-dir",
        output_dir,
        "--prediction-horizon",
        prediction_horizon,
        "--training-horizon",
        training_horizon,
        "--evaluation-horizon",
        evaluation_horizon,
        "--gamma",
        gamma,
        "--train-tasks",
        train_tasks,
        "--validation-tasks",
        validation_tasks,
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--hidden-dimension",
        hidden_dimension,
        "--learning-rate",
        learning_rate,
        "--feasibility-weight",
        feasibility_weight,
        "--threads",
        threads,
    )


def mpc_osqp_recurrent_closed_loop_command(
    checkpoint: Path,
    output_dir: Path,
    *,
    budgets: str,
    actuation: str,
    trials: int,
    control_horizon: int,
    episode_seed: int,
    disturbance_seed: int,
    disturbance_scale: float,
    threads: int,
) -> list[str]:
    return _python_module(
        "experiments.mpc_osqp_residual.evaluate_recurrent_closed_loop",
        "--checkpoint",
        checkpoint,
        "--output-dir",
        output_dir,
        "--budgets",
        budgets,
        "--actuation",
        actuation,
        "--trials",
        trials,
        "--control-horizon",
        control_horizon,
        "--episode-seed",
        episode_seed,
        "--disturbance-seed",
        disturbance_seed,
        "--disturbance-scale",
        disturbance_scale,
        "--threads",
        threads,
    )


def mpc_open_loop_command(
    run_dir: Path,
    *,
    horizon: int | None,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.evaluate_open_loop",
        "--checkpoint",
        run_dir / "best.pt",
    )
    if horizon is not None:
        command.extend(["--horizon", str(horizon)])
    return command


def mpc_closed_loop_command(
    run_dir: Path,
    *,
    budgets: str,
    trials: int | None,
    control_horizon: int | None,
    warm_start: bool = True,
) -> list[str]:
    command = _python_module(
        "experiments.mpc.evaluate_closed_loop",
        "--checkpoint",
        run_dir / "best.pt",
        "--budgets",
        budgets,
        "--warm-start" if warm_start else "--no-warm-start",
    )
    if trials is not None:
        command.extend(["--trials", str(trials)])
    if control_horizon is not None:
        command.extend(["--control-horizon", str(control_horizon)])
    return command


def execute_commands(
    commands: Sequence[Sequence[str]],
    *,
    dry_run: bool,
) -> None:
    for command in commands:
        print(f"+ {shlex.join(command)}", flush=True)
        if not dry_run:
            subprocess.run(
                list(command),
                cwd=REPOSITORY_ROOT,
                check=True,
            )


def _add_training_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_run_dir: Path,
    default_epochs: int = 12,
) -> None:
    parser.add_argument("--run-dir", type=Path, default=default_run_dir)
    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from RUN_DIR/latest.pt.",
    )


def _add_nag_evaluation_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_epochs: bool,
) -> None:
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_NAG_RUN)
    if include_epochs:
        parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=None)


def _add_mpc_evaluation_arguments(
    parser: argparse.ArgumentParser,
    *,
    closed_loop: bool,
) -> None:
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_MPC_RUN)
    if closed_loop:
        parser.add_argument("--budgets", default="0,1,2,3,5,10,15")
        parser.add_argument("--trials", type=int, default=None)
        parser.add_argument("--control-horizon", type=int, default=None)
        parser.add_argument(
            "--warm-start",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
    else:
        parser.add_argument("--horizon", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print underlying commands without executing them.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List available commands.")
    subparsers.add_parser("test", help=COMMAND_DESCRIPTIONS["test"])

    logistic_cost = subparsers.add_parser(
        "logistic-gradient-cost",
        help=COMMAND_DESCRIPTIONS["logistic-gradient-cost"],
    )
    logistic_cost.add_argument(
        "--output-dir", type=Path, default=DEFAULT_LOGISTIC_COST_RUN
    )
    logistic_cost.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_cost.add_argument(
        "--sample-sizes", default="1000,5000,10000,30000,60000"
    )
    logistic_cost.add_argument("--hidden-size", type=int, default=32)
    logistic_cost.add_argument("--repetitions", type=int, default=30)
    logistic_cost.add_argument("--warmup-repetitions", type=int, default=5)
    logistic_cost.add_argument("--verification-iterations", type=int, default=10)
    logistic_cost.add_argument("--threads", type=int, default=1)
    logistic_cost.add_argument(
        "--download", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_prepare = subparsers.add_parser(
        "logistic-prepare-tasks",
        help=COMMAND_DESCRIPTIONS["logistic-prepare-tasks"],
    )
    logistic_prepare.add_argument(
        "--output-dir", type=Path, default=DEFAULT_LOGISTIC_PARTITION_RUN
    )
    logistic_prepare.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_prepare.add_argument("--sample-count", type=int, default=60_000)
    logistic_prepare.add_argument("--l2-regularization", type=float, default=1e-2)
    logistic_prepare.add_argument("--split-seed", type=int, default=92_001)
    logistic_prepare.add_argument(
        "--oracle-splits",
        choices=("validation", "test", "validation,test"),
        default="validation,test",
    )
    logistic_prepare.add_argument("--threads", type=int, default=4)
    logistic_prepare.add_argument(
        "--download", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_training_oracles = subparsers.add_parser(
        "logistic-prepare-training-oracles",
        help=COMMAND_DESCRIPTIONS["logistic-prepare-training-oracles"],
    )
    logistic_training_oracles.add_argument("--output-dir", type=Path, default=None)
    logistic_training_oracles.add_argument(
        "--benchmark-dir", type=Path, default=DEFAULT_LOGISTIC_PARTITION_RUN
    )
    logistic_training_oracles.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_training_oracles.add_argument("--training-tasks", type=int, default=24)
    logistic_training_oracles.add_argument(
        "--oracle-max-iterations", type=int, default=1_000
    )
    logistic_training_oracles.add_argument(
        "--oracle-gradient-tolerance", type=float, default=1e-9
    )
    logistic_training_oracles.add_argument("--threads", type=int, default=4)
    logistic_feature_scales = subparsers.add_parser(
        "logistic-prepare-feature-scales",
        help=COMMAND_DESCRIPTIONS["logistic-prepare-feature-scales"],
    )
    logistic_feature_scales.add_argument(
        "--output", type=Path, default=DEFAULT_LOGISTIC_FEATURE_SCALES
    )
    logistic_feature_scales.add_argument(
        "--benchmark-dir", type=Path, default=DEFAULT_LOGISTIC_PARTITION_RUN
    )
    logistic_feature_scales.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_feature_scales.add_argument("--train-task-limit", type=int, default=24)
    logistic_feature_scales.add_argument("--horizon", type=int, default=160)
    logistic_feature_scales.add_argument("--quantile", type=float, default=0.95)
    logistic_feature_scales.add_argument("--threads", type=int, default=4)
    logistic_temporal = subparsers.add_parser(
        "logistic-temporal-gradient-diagnostic",
        help=COMMAND_DESCRIPTIONS["logistic-temporal-gradient-diagnostic"],
    )
    logistic_temporal.add_argument("--checkpoint", type=Path, required=True)
    logistic_temporal.add_argument("--benchmark-dir", type=Path, default=None)
    logistic_temporal.add_argument("--data-dir", type=Path, default=None)
    logistic_temporal.add_argument("--output-dir", type=Path, default=None)
    logistic_temporal.add_argument(
        "--iterations", default="1,5,10,20,40,60,80,100"
    )
    logistic_temporal.add_argument("--tasks", type=int, default=1)
    logistic_temporal.add_argument("--threads", type=int, default=4)
    logistic_regularization = subparsers.add_parser(
        "logistic-regularization-sweep",
        help=COMMAND_DESCRIPTIONS["logistic-regularization-sweep"],
    )
    logistic_regularization.add_argument(
        "--output-dir", type=Path, default=DEFAULT_LOGISTIC_REGULARIZATION_RUN
    )
    logistic_regularization.add_argument(
        "--benchmark-dir", type=Path, default=DEFAULT_LOGISTIC_PARTITION_RUN
    )
    logistic_regularization.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_regularization.add_argument(
        "--regularizations", default="1e-2,3e-3,1e-3,3e-4"
    )
    logistic_regularization.add_argument(
        "--budgets", default="0,10,20,40,80,160,320,500"
    )
    logistic_regularization.add_argument("--training-tasks", type=int, default=16)
    logistic_regularization.add_argument("--threads", type=int, default=4)
    logistic_regularization.add_argument(
        "--download", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_train = subparsers.add_parser(
        "logistic-smoke-train",
        help=COMMAND_DESCRIPTIONS["logistic-smoke-train"],
    )
    logistic_train.add_argument("--run-dir", type=Path, default=DEFAULT_LOGISTIC_LEARNING_RUN)
    logistic_train.add_argument("--benchmark-dir", type=Path, default=DEFAULT_LOGISTIC_PARTITION_RUN)
    logistic_train.add_argument("--data-dir", type=Path, default=Path("outputs/datasets/mnist"))
    logistic_train.add_argument("--epochs", type=int, default=10)
    logistic_train.add_argument("--horizon", type=int, default=40)
    logistic_train.add_argument("--batch-size", type=int, default=2)
    logistic_train.add_argument("--train-task-limit", type=int, default=24)
    logistic_train.add_argument("--validation-task-limit", type=int, default=8)
    logistic_train.add_argument("--resume", action="store_true")
    logistic_train.add_argument("--initialize-from", type=Path, default=None)
    logistic_train.add_argument("--learning-rate", type=float, default=3e-3)
    logistic_train.add_argument(
        "--loss-mode",
        choices=("relative-objective", "normalized-gap-terminal"),
        default="relative-objective",
    )
    logistic_train.add_argument("--training-oracles", type=Path, default=None)
    logistic_train.add_argument("--terminal-gap-weight", type=float, default=0.0)
    logistic_train.add_argument("--loss-start-iteration", type=int, default=1)
    logistic_train.add_argument("--feature-scales", type=Path, default=None)
    logistic_evaluate = subparsers.add_parser(
        "logistic-smoke-evaluate",
        help=COMMAND_DESCRIPTIONS["logistic-smoke-evaluate"],
    )
    logistic_evaluate.add_argument("--run-dir", type=Path, default=DEFAULT_LOGISTIC_LEARNING_RUN)
    logistic_evaluate.add_argument("--horizon", type=int, default=200)
    logistic_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    logistic_all = subparsers.add_parser(
        "logistic-smoke-all", help=COMMAND_DESCRIPTIONS["logistic-smoke-all"]
    )
    logistic_all.add_argument("--run-dir", type=Path, default=DEFAULT_LOGISTIC_LEARNING_RUN)
    logistic_all.add_argument("--benchmark-dir", type=Path, default=DEFAULT_LOGISTIC_PARTITION_RUN)
    logistic_all.add_argument("--data-dir", type=Path, default=Path("outputs/datasets/mnist"))
    logistic_all.add_argument("--epochs", type=int, default=10)
    logistic_all.add_argument("--training-horizon", type=int, default=40)
    logistic_all.add_argument("--evaluation-horizon", type=int, default=200)
    logistic_all.add_argument("--batch-size", type=int, default=2)
    logistic_all.add_argument("--train-task-limit", type=int, default=24)
    logistic_all.add_argument("--validation-task-limit", type=int, default=8)
    logistic_all.add_argument("--resume", action="store_true")
    logistic_all.add_argument("--initialize-from", type=Path, default=None)
    logistic_all.add_argument("--learning-rate", type=float, default=3e-3)
    logistic_all.add_argument(
        "--loss-mode",
        choices=("relative-objective", "normalized-gap-terminal"),
        default="relative-objective",
    )
    logistic_all.add_argument("--training-oracles", type=Path, default=None)
    logistic_all.add_argument("--terminal-gap-weight", type=float, default=0.0)
    logistic_all.add_argument("--loss-start-iteration", type=int, default=1)
    logistic_all.add_argument("--feature-scales", type=Path, default=None)
    logistic_multiseed = subparsers.add_parser(
        "logistic-multiseed",
        help=COMMAND_DESCRIPTIONS["logistic-multiseed"],
    )
    logistic_multiseed.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/logistic/mnist_partition_learning_smoke"),
    )
    logistic_multiseed.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
        ),
    )
    logistic_multiseed.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_multiseed.add_argument("--model-seeds", default="93001,93011,93021")
    logistic_multiseed.add_argument("--epochs", type=int, default=10)
    logistic_multiseed.add_argument("--training-horizon", type=int, default=40)
    logistic_multiseed.add_argument("--evaluation-horizon", type=int, default=500)
    logistic_multiseed.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_two_stage = subparsers.add_parser(
        "logistic-two-stage-multiseed",
        help=COMMAND_DESCRIPTIONS["logistic-two-stage-multiseed"],
    )
    logistic_two_stage.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/logistic/mnist_partition_learning_smoke"),
    )
    logistic_two_stage.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
        ),
    )
    logistic_two_stage.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_two_stage.add_argument("--training-oracles", type=Path, default=None)
    logistic_two_stage.add_argument("--feature-scales", type=Path, default=None)
    logistic_two_stage.add_argument("--model-seeds", default="93001,93011,93021")
    logistic_two_stage.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_confirmation = subparsers.add_parser(
        "logistic-confirm", help=COMMAND_DESCRIPTIONS["logistic-confirm"]
    )
    logistic_confirmation.add_argument(
        "--confirmation-root",
        type=Path,
        default=Path("outputs/logistic/mnist_partition_learning_confirmation"),
    )
    logistic_confirmation.add_argument(
        "--development-root",
        type=Path,
        default=Path("outputs/logistic/mnist_partition_learning_smoke"),
    )
    logistic_confirmation.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
        ),
    )
    logistic_confirmation.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_confirmation.add_argument("--training-oracles", type=Path, default=None)
    logistic_confirmation.add_argument("--model-seeds", default="93001,93011,93021")
    logistic_confirmation.add_argument("--clean-rerun-seeds", default="93001")
    logistic_confirmation.add_argument("--threads", type=int, default=4)
    logistic_confirmation.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_confirmation.add_argument("--evaluate-test", action="store_true")
    for name in ("logistic-lgl2o-train", "logistic-lgl2o-all"):
        lgl2o_train = subparsers.add_parser(name, help=COMMAND_DESCRIPTIONS[name])
        lgl2o_train.add_argument(
            "--run-dir",
            type=Path,
            default=Path("outputs/logistic/lgl2o/base_seed_94001"),
        )
        lgl2o_train.add_argument(
            "--benchmark-dir",
            type=Path,
            default=Path(
                "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
            ),
        )
        lgl2o_train.add_argument(
            "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
        )
        lgl2o_train.add_argument("--training-oracles", type=Path, default=None)
        lgl2o_train.add_argument("--epochs", type=int, default=20)
        lgl2o_train.add_argument("--training-horizon", type=int, default=100)
        lgl2o_train.add_argument("--evaluation-horizon", type=int, default=500)
        lgl2o_train.add_argument("--model-seed", type=int, default=94001)
        lgl2o_train.add_argument("--dataloader-seed", type=int, default=94002)
        lgl2o_train.add_argument("--threads", type=int, default=4)
        lgl2o_train.add_argument("--resume", action="store_true")
    logistic_lgl2o_evaluate = subparsers.add_parser(
        "logistic-lgl2o-evaluate",
        help=COMMAND_DESCRIPTIONS["logistic-lgl2o-evaluate"],
    )
    logistic_lgl2o_evaluate.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/logistic/lgl2o/base_seed_94001"),
    )
    logistic_lgl2o_evaluate.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    logistic_lgl2o_evaluate.add_argument("--horizon", type=int, default=500)
    logistic_lgl2o_evaluate.add_argument("--threads", type=int, default=4)
    logistic_same_lstm = subparsers.add_parser(
        "logistic-lgl2o-same-lstm",
        help=COMMAND_DESCRIPTIONS["logistic-lgl2o-same-lstm"],
    )
    logistic_same_lstm.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/logistic/lgl2o_same_lstm"),
    )
    logistic_same_lstm.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
        ),
    )
    logistic_same_lstm.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_same_lstm.add_argument("--training-oracles", type=Path, default=None)
    logistic_same_lstm.add_argument("--feature-scales", type=Path, default=None)
    logistic_same_lstm.add_argument(
        "--decaying-checkpoint",
        type=Path,
        default=None,
    )
    logistic_same_lstm.add_argument("--decaying-root", type=Path, default=None)
    logistic_same_lstm.add_argument(
        "--model-seeds", default="93001,93011,93021"
    )
    logistic_same_lstm.add_argument("--stage1-epochs", type=int, default=20)
    logistic_same_lstm.add_argument("--stage1-horizon", type=int, default=100)
    logistic_same_lstm.add_argument(
        "--stage1-learning-rate", type=float, default=3e-3
    )
    logistic_same_lstm.add_argument("--stage2-epochs", type=int, default=5)
    logistic_same_lstm.add_argument("--stage2-horizon", type=int, default=160)
    logistic_same_lstm.add_argument("--stage2-loss-start", type=int, default=100)
    logistic_same_lstm.add_argument(
        "--stage2-learning-rate", type=float, default=1e-3
    )
    logistic_same_lstm.add_argument(
        "--terminal-gap-weight", type=float, default=1.0
    )
    logistic_same_lstm.add_argument("--evaluation-horizon", type=int, default=500)
    logistic_same_lstm.add_argument("--batch-size", type=int, default=2)
    logistic_same_lstm.add_argument("--train-task-limit", type=int, default=24)
    logistic_same_lstm.add_argument(
        "--validation-task-limit", type=int, default=8
    )
    logistic_same_lstm.add_argument("--hidden-size", type=int, default=32)
    logistic_same_lstm.add_argument(
        "--initial-envelope", type=float, default=0.02
    )
    logistic_same_lstm.add_argument("--threads", type=int, default=4)
    logistic_same_lstm.add_argument(
        "--reuse-existing", action=argparse.BooleanOptionalAction, default=True
    )
    logistic_lgl2o_aggregate = subparsers.add_parser(
        "logistic-lgl2o-aggregate",
        help=COMMAND_DESCRIPTIONS["logistic-lgl2o-aggregate"],
    )
    logistic_lgl2o_aggregate.add_argument(
        "--run-root", type=Path, default=Path(
            "outputs/logistic/lgl2o_same_lstm_fixed_features"
        )
    )
    logistic_lgl2o_aggregate.add_argument(
        "--aggregate-summary", type=Path, default=None
    )
    logistic_lgl2o_aggregate.add_argument("--output-dir", type=Path, default=None)
    logistic_lgl2o_aggregate.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    logistic_frozen_test_aggregate = subparsers.add_parser(
        "logistic-aggregate-frozen-test",
        help=COMMAND_DESCRIPTIONS["logistic-aggregate-frozen-test"],
    )
    logistic_frozen_test_aggregate.add_argument(
        "--run-root",
        type=Path,
        default=Path("outputs/logistic/lgl2o_same_lstm_fixed_features"),
    )
    logistic_frozen_test_aggregate.add_argument(
        "--source-summary", type=Path, default=None
    )
    logistic_frozen_test_aggregate.add_argument(
        "--output-dir", type=Path, default=None
    )
    logistic_freeze = subparsers.add_parser(
        "logistic-freeze-test-protocol",
        help=COMMAND_DESCRIPTIONS["logistic-freeze-test-protocol"],
    )
    logistic_freeze.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/logistic/frozen_protocols/"
            "logistic_same_lstm_lgl2o_test_v1.json"
        ),
    )
    logistic_freeze.add_argument(
        "--run-root",
        type=Path,
        default=Path("outputs/logistic/lgl2o_same_lstm_fixed_features"),
    )
    logistic_freeze.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path(
            "outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001"
        ),
    )
    logistic_freeze.add_argument(
        "--data-dir", type=Path, default=Path("outputs/datasets/mnist")
    )
    logistic_freeze.add_argument(
        "--feature-scales", type=Path, default=DEFAULT_LOGISTIC_FEATURE_SCALES
    )
    logistic_freeze.add_argument("--threads", type=int, default=4)
    logistic_freeze.add_argument("--validate-only", action="store_true")
    logistic_runtime = subparsers.add_parser(
        "logistic-runtime", help=COMMAND_DESCRIPTIONS["logistic-runtime"]
    )
    logistic_runtime.add_argument("--checkpoint", type=Path, required=True)
    logistic_runtime.add_argument("--evaluation-summary", type=Path, default=None)
    logistic_runtime.add_argument("--output-dir", type=Path, default=None)
    logistic_runtime.add_argument("--tasks", type=int, default=4)
    logistic_runtime.add_argument("--timing-horizon", type=int, default=100)
    logistic_runtime.add_argument("--repetitions", type=int, default=5)
    logistic_runtime.add_argument("--threads", type=int, default=1)

    nag_train = subparsers.add_parser(
        "nag-smoke-train", help=COMMAND_DESCRIPTIONS["nag-smoke-train"]
    )
    _add_training_arguments(nag_train, default_run_dir=DEFAULT_NAG_RUN)
    nag_evaluate = subparsers.add_parser(
        "nag-smoke-evaluate", help=COMMAND_DESCRIPTIONS["nag-smoke-evaluate"]
    )
    _add_nag_evaluation_arguments(nag_evaluate, include_epochs=False)
    nag_all = subparsers.add_parser(
        "nag-smoke-all", help=COMMAND_DESCRIPTIONS["nag-smoke-all"]
    )
    _add_nag_evaluation_arguments(nag_all, include_epochs=True)

    mpc_train = subparsers.add_parser(
        "mpc-smoke-train", help=COMMAND_DESCRIPTIONS["mpc-smoke-train"]
    )
    _add_training_arguments(mpc_train, default_run_dir=DEFAULT_MPC_RUN)
    mpc_quadcopter = subparsers.add_parser(
        "mpc-quadcopter-baselines",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-baselines"],
    )
    mpc_quadcopter.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mpc_quadcopter/baseline_validation"),
    )
    mpc_quadcopter.add_argument("--prediction-horizon", type=int, default=10)
    mpc_quadcopter.add_argument(
        "--iterations",
        "--pgd-iterations",
        dest="iterations",
        type=int,
        default=5_000,
        help="Common iteration budget for PGD and FISTA.",
    )
    mpc_profile = subparsers.add_parser(
        "mpc-quadcopter-profile",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-profile"],
    )
    mpc_profile.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mpc_quadcopter/distribution_profile"),
    )
    mpc_profile.add_argument("--prediction-horizon", type=int, default=10)
    mpc_profile.add_argument("--train-size", type=int, default=512)
    mpc_profile.add_argument("--validation-size", type=int, default=128)
    mpc_profile.add_argument("--test-size", type=int, default=128)
    mpc_profile.add_argument("--train-spread", type=float, default=1.0)
    mpc_profile.add_argument("--validation-spread", type=float, default=1.0)
    mpc_profile.add_argument("--test-spread", type=float, default=1.0)
    mpc_profile.add_argument(
        "--evaluation-split",
        choices=("train", "validation", "test"),
        default="validation",
    )
    mpc_profile.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_learn_train = subparsers.add_parser(
        "mpc-quadcopter-learn-train",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-learn-train"],
    )
    _add_training_arguments(
        quad_learn_train,
        default_run_dir=DEFAULT_QUADCOPTER_LEARNING_RUN,
        default_epochs=8,
    )
    quad_learn_evaluate = subparsers.add_parser(
        "mpc-quadcopter-learn-evaluate",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-learn-evaluate"],
    )
    quad_learn_evaluate.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_LEARNING_RUN,
    )
    quad_learn_evaluate.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_learn_evaluate.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_learn_all = subparsers.add_parser(
        "mpc-quadcopter-learn-all",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-learn-all"],
    )
    _add_training_arguments(
        quad_learn_all,
        default_run_dir=DEFAULT_QUADCOPTER_LEARNING_RUN,
        default_epochs=8,
    )
    quad_learn_all.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_learn_all.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_cold_train = subparsers.add_parser(
        "mpc-quadcopter-cold-train",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-cold-train"],
    )
    _add_training_arguments(
        quad_cold_train,
        default_run_dir=DEFAULT_QUADCOPTER_COLD_START_RUN,
        default_epochs=40,
    )
    quad_cold_train.add_argument("--seed-index", type=int, default=0)
    quad_cold_evaluate = subparsers.add_parser(
        "mpc-quadcopter-cold-evaluate",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-cold-evaluate"],
    )
    quad_cold_evaluate.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_COLD_START_RUN,
    )
    quad_cold_evaluate.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_cold_evaluate.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_cold_all = subparsers.add_parser(
        "mpc-quadcopter-cold-all",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-cold-all"],
    )
    _add_training_arguments(
        quad_cold_all,
        default_run_dir=DEFAULT_QUADCOPTER_COLD_START_RUN,
        default_epochs=40,
    )
    quad_cold_all.add_argument("--seed-index", type=int, default=0)
    quad_cold_all.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_cold_all.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_cold_sweep = subparsers.add_parser(
        "mpc-quadcopter-cold-sweep",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-cold-sweep"],
    )
    quad_cold_sweep.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_COLD_START_RUN,
    )
    quad_cold_sweep.add_argument("--spreads", default="1,1.5,2")
    quad_cold_sweep.add_argument("--task-seed", type=int, default=76_101)
    quad_cold_sweep.add_argument("--tasks", type=int, default=512)
    quad_cold_sweep.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_cold_multiseed = subparsers.add_parser(
        "mpc-quadcopter-cold-multiseed",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-cold-multiseed"],
    )
    quad_cold_multiseed.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/mpc_quadcopter/cold_start_medium"),
    )
    quad_cold_multiseed.add_argument(
        "--seed-indices",
        default="0,1,2",
    )
    quad_cold_multiseed.add_argument("--epochs", type=int, default=40)
    quad_cold_multiseed.add_argument(
        "--budgets",
        default="0,1,2,5,10,20,50,100,200",
    )
    quad_cold_multiseed.add_argument(
        "--reuse-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    quad_trajectory_closed_loop = subparsers.add_parser(
        "mpc-quadcopter-trajectory-closed-loop",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-trajectory-closed-loop"
        ],
    )
    quad_trajectory_closed_loop.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_COLD_START_RUN,
    )
    quad_trajectory_closed_loop.add_argument(
        "--budgets",
        default="5,10,20",
    )
    quad_trajectory_closed_loop.add_argument("--trials", type=int, default=32)
    quad_trajectory_closed_loop.add_argument(
        "--control-horizon", type=int, default=30
    )
    quad_trajectory_closed_loop.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    quad_reference_ablation = subparsers.add_parser(
        "mpc-quadcopter-reference-ablation",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-reference-ablation"],
    )
    quad_reference_ablation.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_COLD_START_RUN,
    )
    quad_reference_ablation.add_argument("--budgets", default="5,10,20")
    quad_reference_ablation.add_argument("--trials", type=int, default=32)
    quad_reference_ablation.add_argument(
        "--control-horizon", type=int, default=30
    )
    quad_reference_ablation.add_argument(
        "--transition-steps", type=int, default=11
    )
    quad_rollout_data = subparsers.add_parser(
        "mpc-quadcopter-generate-rollout-data",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-generate-rollout-data"
        ],
    )
    quad_rollout_data.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_DATA,
    )
    quad_rollout_data.add_argument("--train-episodes", type=int, default=64)
    quad_rollout_data.add_argument(
        "--validation-episodes", type=int, default=16
    )
    quad_rollout_data.add_argument("--test-episodes", type=int, default=16)
    quad_rollout_data.add_argument(
        "--control-horizon", type=int, default=30
    )
    quad_rollout_train = subparsers.add_parser(
        "mpc-quadcopter-rollout-smoke-train",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-rollout-smoke-train"
        ],
    )
    _add_training_arguments(
        quad_rollout_train,
        default_run_dir=DEFAULT_QUADCOPTER_ROLLOUT_LEARNING_RUN,
        default_epochs=8,
    )
    quad_rollout_train.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_DATA,
    )
    quad_rollout_train.add_argument("--seed-index", type=int, default=0)
    quad_rollout_train.add_argument("--optimizer-horizon", type=int, default=20)
    quad_rollout_evaluate = subparsers.add_parser(
        "mpc-quadcopter-rollout-smoke-evaluate",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-rollout-smoke-evaluate"
        ],
    )
    quad_rollout_evaluate.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_LEARNING_RUN,
    )
    quad_rollout_evaluate.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_rollout_evaluate.add_argument("--budgets", default="0,5,10,20")
    quad_rollout_all = subparsers.add_parser(
        "mpc-quadcopter-rollout-smoke-all",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-rollout-smoke-all"
        ],
    )
    _add_training_arguments(
        quad_rollout_all,
        default_run_dir=DEFAULT_QUADCOPTER_ROLLOUT_LEARNING_RUN,
        default_epochs=8,
    )
    quad_rollout_all.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_DATA,
    )
    quad_rollout_all.add_argument("--seed-index", type=int, default=0)
    quad_rollout_all.add_argument("--optimizer-horizon", type=int, default=20)
    quad_rollout_all.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_rollout_all.add_argument("--budgets", default="0,5,10,20")
    quad_rollout_multiseed = subparsers.add_parser(
        "mpc-quadcopter-rollout-multiseed",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-rollout-multiseed"
        ],
    )
    quad_rollout_multiseed.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_CONFIRM_DATA,
    )
    quad_rollout_multiseed.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT,
    )
    quad_rollout_multiseed.add_argument(
        "--seed-indices",
        default="0,1,2",
    )
    quad_rollout_multiseed.add_argument("--epochs", type=int, default=20)
    quad_rollout_multiseed.add_argument("--optimizer-horizon", type=int, default=20)
    quad_rollout_multiseed.add_argument(
        "--budgets",
        default="0,5,10,20,50,100,200",
    )
    quad_rollout_multiseed.add_argument(
        "--reuse-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    quad_rollout_multiseed.add_argument("--train-only", action="store_true")
    quad_nondecaying_train = subparsers.add_parser(
        "mpc-quadcopter-nondecaying-train",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-nondecaying-train"],
    )
    quad_nondecaying_train.add_argument(
        "--dataset-dir", type=Path, default=DEFAULT_QUADCOPTER_ROLLOUT_CONFIRM_DATA
    )
    quad_nondecaying_train.add_argument(
        "--output-root", type=Path,
        default=Path(
            "outputs/mpc_quadcopter/constant_yaw_rollout_h50_nondecaying_multiseed_256"
        ),
    )
    quad_nondecaying_train.add_argument("--seed-indices", default="0,1,2")
    quad_nondecaying_train.add_argument("--epochs", type=int, default=20)
    quad_nondecaying_train.add_argument("--optimizer-horizon", type=int, default=50)
    quad_lgl2o_compare = subparsers.add_parser(
        "mpc-quadcopter-lgl2o-compare",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-lgl2o-compare"],
    )
    quad_lgl2o_compare.add_argument("--decaying-root", type=Path, default=Path(
        "outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256"
    ))
    quad_lgl2o_compare.add_argument("--nondecaying-root", type=Path, default=Path(
        "outputs/mpc_quadcopter/constant_yaw_rollout_h50_nondecaying_multiseed_256"
    ))
    quad_lgl2o_compare.add_argument("--output-dir", type=Path, default=None)
    quad_lgl2o_compare.add_argument("--split", choices=("validation", "test"), default="validation")
    quad_lgl2o_compare.add_argument("--episodes", type=int, default=None)
    quad_lgl2o_compare.add_argument("--control-horizon", type=int, default=None)
    quad_lgl2o_compare.add_argument("--qp-budgets", default="0,1,2,5,10,20,50,100,200")
    quad_lgl2o_compare.add_argument("--closed-loop-budgets", default="0,5,10,20,50,100,200")
    quad_lgl2o_compare.add_argument("--batch-size", type=int, default=64)
    quad_lgl2o_compare.add_argument("--threads", type=int, default=1)
    quad_lgl2o_compare.add_argument("--mode", choices=("qp", "closed-loop", "both"), default="both")
    quad_lgl2o_compare.add_argument("--resume", action="store_true")
    quad_fista_train = subparsers.add_parser(
        "mpc-quadcopter-fista-train",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-fista-train"],
    )
    _add_training_arguments(
        quad_fista_train,
        default_run_dir=DEFAULT_QUADCOPTER_FISTA_RUN,
        default_epochs=20,
    )
    quad_fista_train.add_argument(
        "--dataset-dir", type=Path, default=DEFAULT_QUADCOPTER_ROLLOUT_CONFIRM_DATA
    )
    quad_fista_train.add_argument("--training-horizon", type=int, default=100)
    quad_fista_train.add_argument("--gamma", type=float, default=0.90)
    quad_fista_train.add_argument("--late-stage-weight", type=float, default=0.0)
    quad_fista_train.add_argument("--batch-size", type=int, default=64)
    quad_fista_train.add_argument("--seed-index", type=int, default=0)
    quad_fista_train.add_argument("--train-episodes", type=int, default=None)
    quad_fista_train.add_argument("--validation-episodes", type=int, default=None)
    quad_fista_train.add_argument("--threads", type=int, default=1)
    quad_fista_evaluate = subparsers.add_parser(
        "mpc-quadcopter-fista-evaluate",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-fista-evaluate"],
    )
    quad_fista_evaluate.add_argument(
        "--run-dir", type=Path, default=DEFAULT_QUADCOPTER_FISTA_RUN
    )
    quad_fista_evaluate.add_argument("--output-dir", type=Path, default=None)
    quad_fista_evaluate.add_argument("--budgets", default="0,5,10,20,50,100,200")
    quad_fista_evaluate.add_argument("--episodes", type=int, default=None)
    quad_fista_evaluate.add_argument("--control-steps", type=int, default=None)
    quad_fista_evaluate.add_argument("--qp-batch-size", type=int, default=128)
    quad_fista_evaluate.add_argument("--threads", type=int, default=1)
    quad_rollout_shift = subparsers.add_parser(
        "mpc-quadcopter-rollout-shift",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-rollout-shift"],
    )
    quad_rollout_shift.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_CONFIRM_DATA,
    )
    quad_rollout_shift.add_argument(
        "--model-root",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT,
    )
    quad_rollout_shift.add_argument("--output-dir", type=Path, default=None)
    quad_rollout_shift.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
    )
    quad_rollout_shift.add_argument("--seed-indices", default="0,1,2")
    quad_rollout_shift.add_argument("--budgets", default="5,10,20")
    quad_rollout_shift.add_argument("--episodes", type=int, default=None)
    quad_rollout_shift.add_argument("--neighbors", type=int, default=5)
    quad_rollout_shift.add_argument(
        "--bootstrap-replicates", type=int, default=2000
    )
    quad_rollout_association = subparsers.add_parser(
        "mpc-quadcopter-rollout-shift-association",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-rollout-shift-association"
        ],
    )
    quad_rollout_association.add_argument(
        "--diagnostic-dir",
        type=Path,
        default=(
            DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT
            / "validation_distribution_shift"
        ),
    )
    quad_rollout_association.add_argument(
        "--output-dir", type=Path, default=None
    )
    quad_rollout_association.add_argument(
        "--bootstrap-replicates", type=int, default=2000
    )
    quad_rollout_association.add_argument(
        "--bootstrap-seed", type=int, default=92_001
    )
    quad_rollout_training_audit = subparsers.add_parser(
        "mpc-quadcopter-rollout-training-audit",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-rollout-training-audit"
        ],
    )
    quad_rollout_training_audit.add_argument(
        "--model-root",
        type=Path,
        default=DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT,
    )
    quad_rollout_training_audit.add_argument(
        "--output-dir", type=Path, default=None
    )
    quad_rollout_training_audit.add_argument(
        "--seed-indices", default="0,1,2"
    )
    quad_rollout_training_audit.add_argument(
        "--recent-window", type=int, default=5
    )
    quad_trajectory_visualize = subparsers.add_parser(
        "mpc-quadcopter-trajectory-visualize",
        help=COMMAND_DESCRIPTIONS[
            "mpc-quadcopter-trajectory-visualize"
        ],
    )
    quad_trajectory_visualize.add_argument(
        "--diagnostic-dir",
        type=Path,
        default=(
            DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT
            / "validation_distribution_shift"
        ),
    )
    quad_trajectory_visualize.add_argument(
        "--output-dir", type=Path, default=None
    )
    quad_trajectory_visualize.add_argument("--budgets", default="5,10,20")
    quad_trajectory_visualize.add_argument(
        "--model-seed", type=int, default=86_001
    )
    quad_trajectory_visualize.add_argument(
        "--challenge-quantile", type=float, default=0.90
    )
    quad_trajectory_visualize.add_argument(
        "--challenge-budget", type=int, default=5
    )
    quad_online_timing = subparsers.add_parser(
        "mpc-quadcopter-online-timing",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-online-timing"],
    )
    quad_online_timing.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT
            / "seed_86001"
            / "best.pt"
        ),
    )
    quad_online_timing.add_argument("--dataset-dir", type=Path, default=None)
    quad_online_timing.add_argument("--output-dir", type=Path, default=None)
    quad_online_timing.add_argument(
        "--baseline-budgets",
        default="1,2,5,10,20,30,50,75,100,150,200,300",
    )
    quad_online_timing.add_argument(
        "--learned-budgets", default="1,2,5,10,20"
    )
    quad_online_timing.add_argument(
        "--target-learned-budgets", default="5,10,20"
    )
    quad_online_timing.add_argument("--qp-samples", type=int, default=64)
    quad_online_timing.add_argument("--repetitions", type=int, default=5)
    quad_online_timing.add_argument(
        "--warmup-repetitions", type=int, default=3
    )
    quad_online_timing.add_argument(
        "--closed-loop-episodes", type=int, default=16
    )
    quad_online_timing.add_argument(
        "--control-horizon", type=int, default=30
    )
    quad_online_timing.add_argument(
        "--initializations",
        choices=("cold", "warm", "both"),
        default="both",
    )
    quad_test_runtime = subparsers.add_parser(
        "mpc-quadcopter-test-runtime",
        help=COMMAND_DESCRIPTIONS["mpc-quadcopter-test-runtime"],
    )
    quad_test_runtime.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=tuple(
            DEFAULT_QUADCOPTER_ROLLOUT_MULTISEED_ROOT / f"seed_{seed}" / "best.pt"
            for seed in (86001, 86002, 86003)
        ),
    )
    quad_test_runtime.add_argument("--dataset-dir", type=Path, default=None)
    quad_test_runtime.add_argument(
        "--split", choices=("validation", "test"), default="test"
    )
    quad_test_runtime.add_argument("--output-dir", type=Path, default=None)
    quad_test_runtime.add_argument("--budgets", default="5,10,20,50,100,200")
    quad_test_runtime.add_argument("--episodes", type=int, default=None)
    quad_test_runtime.add_argument("--control-horizon", type=int, default=None)
    quad_test_runtime.add_argument("--threads", type=int, default=1)
    quad_test_runtime.add_argument("--warmup-steps", type=int, default=2)
    quad_test_runtime.add_argument("--resume", action="store_true")
    quad_test_runtime.add_argument("--overwrite", action="store_true")
    osqp_residual = subparsers.add_parser(
        "mpc-osqp-residual-smoke",
        help=COMMAND_DESCRIPTIONS["mpc-osqp-residual-smoke"],
    )
    osqp_residual.add_argument(
        "--output-dir", type=Path, default=DEFAULT_MPC_OSQP_RESIDUAL_RUN
    )
    osqp_residual.add_argument("--prediction-horizon", type=int, default=10)
    osqp_residual.add_argument("--truncated-iterations", type=int, default=10)
    osqp_residual.add_argument("--train-tasks", type=int, default=256)
    osqp_residual.add_argument("--validation-tasks", type=int, default=64)
    osqp_residual.add_argument("--epochs", type=int, default=20)
    osqp_residual.add_argument("--batch-size", type=int, default=32)
    osqp_residual.add_argument("--hidden-dimension", type=int, default=128)
    osqp_residual.add_argument("--learning-rate", type=float, default=2e-3)
    osqp_residual.add_argument("--threads", type=int, default=1)
    osqp_residual_multibudget = subparsers.add_parser(
        "mpc-osqp-residual-multibudget",
        help=COMMAND_DESCRIPTIONS["mpc-osqp-residual-multibudget"],
    )
    osqp_residual_multibudget.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MPC_OSQP_RESIDUAL_MULTIBUDGET_RUN,
    )
    osqp_residual_multibudget.add_argument(
        "--training-budgets", default="5,10,20,40"
    )
    osqp_residual_multibudget.add_argument(
        "--evaluation-budgets", default="1,2,5,10,20,40,80"
    )
    osqp_residual_multibudget.add_argument("--gamma", type=float, default=0.95)
    osqp_residual_multibudget.add_argument("--train-tasks", type=int, default=256)
    osqp_residual_multibudget.add_argument(
        "--validation-tasks", type=int, default=64
    )
    osqp_residual_multibudget.add_argument("--epochs", type=int, default=20)
    osqp_residual_multibudget.add_argument("--batch-size", type=int, default=64)
    osqp_residual_multibudget.add_argument(
        "--hidden-dimension", type=int, default=128
    )
    osqp_residual_multibudget.add_argument(
        "--timing-repetitions", type=int, default=5
    )
    osqp_residual_multibudget.add_argument("--threads", type=int, default=1)
    osqp_raw_primal = subparsers.add_parser(
        "mpc-osqp-raw-primal-smoke",
        help=COMMAND_DESCRIPTIONS["mpc-osqp-raw-primal-smoke"],
    )
    osqp_raw_primal.add_argument(
        "--output-dir", type=Path, default=DEFAULT_MPC_OSQP_RAW_PRIMAL_RUN
    )
    osqp_raw_primal.add_argument(
        "--training-budgets", default="1,2,3,5,8,10,20,40"
    )
    osqp_raw_primal.add_argument(
        "--evaluation-budgets", default="1,2,3,5,8,10,15,20,30,40,60,80"
    )
    osqp_raw_primal.add_argument("--gamma", type=float, default=0.95)
    osqp_raw_primal.add_argument("--train-tasks", type=int, default=128)
    osqp_raw_primal.add_argument("--validation-tasks", type=int, default=32)
    osqp_raw_primal.add_argument("--epochs", type=int, default=15)
    osqp_raw_primal.add_argument("--batch-size", type=int, default=64)
    osqp_raw_primal.add_argument("--hidden-dimension", type=int, default=128)
    osqp_raw_primal.add_argument("--feasibility-weight", type=float, default=0.1)
    osqp_raw_primal.add_argument("--threads", type=int, default=1)
    osqp_recurrent = subparsers.add_parser(
        "mpc-osqp-recurrent-smoke",
        help=COMMAND_DESCRIPTIONS["mpc-osqp-recurrent-smoke"],
    )
    osqp_recurrent.add_argument(
        "--output-dir", type=Path, default=DEFAULT_MPC_OSQP_RECURRENT_RUN
    )
    osqp_recurrent.add_argument("--prediction-horizon", type=int, default=10)
    osqp_recurrent.add_argument("--training-horizon", type=int, default=20)
    osqp_recurrent.add_argument("--evaluation-horizon", type=int, default=80)
    osqp_recurrent.add_argument("--gamma", type=float, default=0.95)
    osqp_recurrent.add_argument("--train-tasks", type=int, default=128)
    osqp_recurrent.add_argument("--validation-tasks", type=int, default=32)
    osqp_recurrent.add_argument("--epochs", type=int, default=15)
    osqp_recurrent.add_argument("--batch-size", type=int, default=32)
    osqp_recurrent.add_argument("--hidden-dimension", type=int, default=128)
    osqp_recurrent.add_argument("--learning-rate", type=float, default=2e-3)
    osqp_recurrent.add_argument("--feasibility-weight", type=float, default=0.1)
    osqp_recurrent.add_argument("--threads", type=int, default=1)
    osqp_recurrent_closed_loop = subparsers.add_parser(
        "mpc-osqp-recurrent-closed-loop",
        help=COMMAND_DESCRIPTIONS["mpc-osqp-recurrent-closed-loop"],
    )
    osqp_recurrent_closed_loop.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_MPC_OSQP_RECURRENT_CHECKPOINT
    )
    osqp_recurrent_closed_loop.add_argument(
        "--output-dir", type=Path, default=DEFAULT_MPC_OSQP_RECURRENT_CLOSED_LOOP_RUN
    )
    osqp_recurrent_closed_loop.add_argument("--budgets", default="80,100")
    osqp_recurrent_closed_loop.add_argument("--actuation", default="raw,clip")
    osqp_recurrent_closed_loop.add_argument("--trials", type=int, default=16)
    osqp_recurrent_closed_loop.add_argument("--control-horizon", type=int, default=20)
    osqp_recurrent_closed_loop.add_argument("--episode-seed", type=int, default=99401)
    osqp_recurrent_closed_loop.add_argument(
        "--disturbance-seed", type=int, default=99501
    )
    osqp_recurrent_closed_loop.add_argument(
        "--disturbance-scale", type=float, default=0.0
    )
    osqp_recurrent_closed_loop.add_argument("--threads", type=int, default=1)
    mpc_open = subparsers.add_parser(
        "mpc-open-loop", help=COMMAND_DESCRIPTIONS["mpc-open-loop"]
    )
    _add_mpc_evaluation_arguments(mpc_open, closed_loop=False)
    mpc_closed = subparsers.add_parser(
        "mpc-closed-loop", help=COMMAND_DESCRIPTIONS["mpc-closed-loop"]
    )
    _add_mpc_evaluation_arguments(mpc_closed, closed_loop=True)
    mpc_all = subparsers.add_parser(
        "mpc-smoke-all", help=COMMAND_DESCRIPTIONS["mpc-smoke-all"]
    )
    _add_training_arguments(mpc_all, default_run_dir=DEFAULT_MPC_RUN)
    mpc_all.add_argument("--open-loop-horizon", type=int, default=None)
    mpc_all.add_argument("--budgets", default="0,1,2,3,5,10,15")
    mpc_all.add_argument("--trials", type=int, default=None)
    mpc_all.add_argument("--control-horizon", type=int, default=None)
    mpc_all.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    smoke_all = subparsers.add_parser(
        "smoke-all", help=COMMAND_DESCRIPTIONS["smoke-all"]
    )
    smoke_all.add_argument("--nag-run-dir", type=Path, default=DEFAULT_NAG_RUN)
    smoke_all.add_argument("--mpc-run-dir", type=Path, default=DEFAULT_MPC_RUN)
    smoke_all.add_argument("--epochs", type=int, default=12)
    smoke_all.add_argument("--budgets", default="0,1,2,3,5,10,15")
    smoke_all.add_argument("--trials", type=int, default=None)
    smoke_all.add_argument("--control-horizon", type=int, default=None)
    smoke_all.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def commands_for_args(args: argparse.Namespace) -> list[list[str]]:
    if args.command == "test":
        return [_python_module("unittest", "discover", "-s", "tests", "-v")]
    if args.command == "logistic-gradient-cost":
        return [
            logistic_gradient_cost_command(
                args.output_dir,
                data_dir=args.data_dir,
                sample_sizes=args.sample_sizes,
                hidden_size=args.hidden_size,
                repetitions=args.repetitions,
                warmup_repetitions=args.warmup_repetitions,
                verification_iterations=args.verification_iterations,
                threads=args.threads,
                download=args.download,
            )
        ]
    if args.command == "logistic-prepare-tasks":
        return [
            logistic_prepare_tasks_command(
                args.output_dir,
                data_dir=args.data_dir,
                sample_count=args.sample_count,
                l2_regularization=args.l2_regularization,
                split_seed=args.split_seed,
                oracle_splits=args.oracle_splits,
                threads=args.threads,
                download=args.download,
            )
        ]
    if args.command == "logistic-prepare-training-oracles":
        return [
            logistic_prepare_training_oracles_command(
                args.output_dir,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                training_tasks=args.training_tasks,
                oracle_max_iterations=args.oracle_max_iterations,
                oracle_gradient_tolerance=args.oracle_gradient_tolerance,
                threads=args.threads,
            )
        ]
    if args.command == "logistic-prepare-feature-scales":
        return [
            logistic_prepare_feature_scales_command(
                args.output,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                train_task_limit=args.train_task_limit,
                horizon=args.horizon,
                quantile=args.quantile,
                threads=args.threads,
            )
        ]
    if args.command == "logistic-temporal-gradient-diagnostic":
        return [
            logistic_temporal_gradient_diagnostic_command(
                args.checkpoint,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                iterations=args.iterations,
                tasks=args.tasks,
                threads=args.threads,
            )
        ]
    if args.command == "logistic-regularization-sweep":
        return [
            logistic_regularization_sweep_command(
                args.output_dir,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                regularizations=args.regularizations,
                budgets=args.budgets,
                training_tasks=args.training_tasks,
                threads=args.threads,
                download=args.download,
            )
        ]
    if args.command == "logistic-smoke-train":
        return [
            logistic_smoke_train_command(
                args.run_dir,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                epochs=args.epochs,
                horizon=args.horizon,
                batch_size=args.batch_size,
                train_task_limit=args.train_task_limit,
                validation_task_limit=args.validation_task_limit,
                resume=args.resume,
                initialize_from=args.initialize_from,
                learning_rate=args.learning_rate,
                loss_mode=args.loss_mode,
                training_oracles=args.training_oracles,
                terminal_gap_weight=args.terminal_gap_weight,
                loss_start_iteration=args.loss_start_iteration,
                feature_scales=args.feature_scales,
            )
        ]
    if args.command == "logistic-smoke-evaluate":
        return [
            logistic_smoke_evaluate_command(
                args.run_dir, horizon=args.horizon, split=args.split
            )
        ]
    if args.command == "logistic-smoke-all":
        return [
            logistic_smoke_train_command(
                args.run_dir,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                epochs=args.epochs,
                horizon=args.training_horizon,
                batch_size=args.batch_size,
                train_task_limit=args.train_task_limit,
                validation_task_limit=args.validation_task_limit,
                resume=args.resume,
                initialize_from=args.initialize_from,
                learning_rate=args.learning_rate,
                loss_mode=args.loss_mode,
                training_oracles=args.training_oracles,
                terminal_gap_weight=args.terminal_gap_weight,
                loss_start_iteration=args.loss_start_iteration,
                feature_scales=args.feature_scales,
            ),
            logistic_smoke_evaluate_command(
                args.run_dir,
                horizon=args.evaluation_horizon,
                split="validation",
            ),
        ]
    if args.command == "logistic-multiseed":
        return [
            logistic_multiseed_command(
                args.output_root,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                model_seeds=args.model_seeds,
                epochs=args.epochs,
                training_horizon=args.training_horizon,
                evaluation_horizon=args.evaluation_horizon,
                reuse_existing=args.reuse_existing,
            )
        ]
    if args.command == "logistic-two-stage-multiseed":
        return [
            logistic_two_stage_multiseed_command(
                args.output_root,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                training_oracles=args.training_oracles,
                model_seeds=args.model_seeds,
                reuse_existing=args.reuse_existing,
                feature_scales=args.feature_scales,
            )
        ]
    if args.command == "logistic-confirm":
        return [
            logistic_confirmation_command(
                args.confirmation_root,
                development_root=args.development_root,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                training_oracles=args.training_oracles,
                model_seeds=args.model_seeds,
                clean_rerun_seeds=args.clean_rerun_seeds,
                threads=args.threads,
                reuse_existing=args.reuse_existing,
                evaluate_test=args.evaluate_test,
            )
        ]
    if args.command == "logistic-lgl2o-train":
        return [
            logistic_lgl2o_train_command(
                args.run_dir,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                training_oracles=args.training_oracles,
                epochs=args.epochs,
                horizon=args.training_horizon,
                model_seed=args.model_seed,
                dataloader_seed=args.dataloader_seed,
                threads=args.threads,
                resume=args.resume,
            )
        ]
    if args.command == "logistic-lgl2o-evaluate":
        return [
            logistic_lgl2o_evaluate_command(
                args.run_dir,
                split=args.split,
                horizon=args.horizon,
                threads=args.threads,
            )
        ]
    if args.command == "logistic-lgl2o-all":
        return [
            logistic_lgl2o_train_command(
                args.run_dir,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                training_oracles=args.training_oracles,
                epochs=args.epochs,
                horizon=args.training_horizon,
                model_seed=args.model_seed,
                dataloader_seed=args.dataloader_seed,
                threads=args.threads,
                resume=args.resume,
            ),
            logistic_lgl2o_evaluate_command(
                args.run_dir,
                split="validation",
                horizon=args.evaluation_horizon,
                threads=args.threads,
            ),
        ]
    if args.command == "logistic-lgl2o-same-lstm":
        return [
            logistic_same_lstm_lgl2o_command(
                args.output_root,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                training_oracles=args.training_oracles,
                feature_scales=args.feature_scales,
                decaying_checkpoint=args.decaying_checkpoint,
                decaying_root=args.decaying_root,
                model_seeds=args.model_seeds,
                stage1_epochs=args.stage1_epochs,
                stage1_horizon=args.stage1_horizon,
                stage1_learning_rate=args.stage1_learning_rate,
                stage2_epochs=args.stage2_epochs,
                stage2_horizon=args.stage2_horizon,
                stage2_loss_start=args.stage2_loss_start,
                stage2_learning_rate=args.stage2_learning_rate,
                terminal_gap_weight=args.terminal_gap_weight,
                evaluation_horizon=args.evaluation_horizon,
                batch_size=args.batch_size,
                train_task_limit=args.train_task_limit,
                validation_task_limit=args.validation_task_limit,
                hidden_size=args.hidden_size,
                initial_envelope=args.initial_envelope,
                threads=args.threads,
                reuse_existing=args.reuse_existing,
            )
        ]
    if args.command == "logistic-lgl2o-aggregate":
        return [
            logistic_same_lstm_lgl2o_aggregate_command(
                args.run_root,
                aggregate_summary=args.aggregate_summary,
                output_dir=args.output_dir,
                split=args.split,
            )
        ]
    if args.command == "logistic-aggregate-frozen-test":
        return [
            logistic_frozen_test_aggregate_command(
                args.run_root,
                source_summary=args.source_summary,
                output_dir=args.output_dir,
            )
        ]
    if args.command == "logistic-freeze-test-protocol":
        return [
            logistic_freeze_test_protocol_command(
                args.output,
                run_root=args.run_root,
                benchmark_dir=args.benchmark_dir,
                data_dir=args.data_dir,
                feature_scales=args.feature_scales,
                threads=args.threads,
                validate_only=args.validate_only,
            )
        ]
    if args.command == "logistic-runtime":
        return [
            logistic_runtime_command(
                args.checkpoint,
                evaluation_summary=args.evaluation_summary,
                output_dir=args.output_dir,
                tasks=args.tasks,
                timing_horizon=args.timing_horizon,
                repetitions=args.repetitions,
                threads=args.threads,
            )
        ]
    if args.command == "nag-smoke-train":
        return [
            nag_train_command(
                args.run_dir, epochs=args.epochs, resume=args.resume
            )
        ]
    if args.command == "nag-smoke-evaluate":
        return [nag_evaluate_command(args.run_dir, horizon=args.horizon)]
    if args.command == "nag-smoke-all":
        return [
            nag_train_command(args.run_dir, epochs=args.epochs, resume=False),
            nag_evaluate_command(args.run_dir, horizon=args.horizon),
        ]
    if args.command == "mpc-smoke-train":
        return [
            mpc_train_command(
                args.run_dir, epochs=args.epochs, resume=args.resume
            )
        ]
    if args.command == "mpc-quadcopter-baselines":
        return [
            mpc_quadcopter_baselines_command(
                args.output_dir,
                prediction_horizon=args.prediction_horizon,
                iterations=args.iterations,
            )
        ]
    if args.command == "mpc-quadcopter-profile":
        return [
            mpc_quadcopter_profile_command(
                args.output_dir,
                prediction_horizon=args.prediction_horizon,
                train_size=args.train_size,
                validation_size=args.validation_size,
                test_size=args.test_size,
                train_spread=args.train_spread,
                validation_spread=args.validation_spread,
                test_spread=args.test_spread,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            )
        ]
    if args.command == "mpc-quadcopter-learn-train":
        return [
            mpc_quadcopter_learn_train_command(
                args.run_dir,
                epochs=args.epochs,
                resume=args.resume,
            )
        ]
    if args.command == "mpc-quadcopter-learn-evaluate":
        return [
            mpc_quadcopter_learn_evaluate_command(
                args.run_dir,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            )
        ]
    if args.command == "mpc-quadcopter-learn-all":
        return [
            mpc_quadcopter_learn_train_command(
                args.run_dir,
                epochs=args.epochs,
                resume=args.resume,
            ),
            mpc_quadcopter_learn_evaluate_command(
                args.run_dir,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            ),
        ]
    if args.command == "mpc-quadcopter-cold-train":
        return [
            mpc_quadcopter_cold_train_command(
                args.run_dir,
                epochs=args.epochs,
                resume=args.resume,
                seed_index=args.seed_index,
            )
        ]
    if args.command == "mpc-quadcopter-cold-evaluate":
        return [
            mpc_quadcopter_learn_evaluate_command(
                args.run_dir,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            )
        ]
    if args.command == "mpc-quadcopter-cold-all":
        return [
            mpc_quadcopter_cold_train_command(
                args.run_dir,
                epochs=args.epochs,
                resume=args.resume,
                seed_index=args.seed_index,
            ),
            mpc_quadcopter_learn_evaluate_command(
                args.run_dir,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            ),
        ]
    if args.command == "mpc-quadcopter-cold-sweep":
        return [
            mpc_quadcopter_cold_sweep_command(
                args.run_dir,
                spreads=args.spreads,
                task_seed=args.task_seed,
                tasks=args.tasks,
                budgets=args.budgets,
            )
        ]
    if args.command == "mpc-quadcopter-cold-multiseed":
        return [
            mpc_quadcopter_cold_multiseed_command(
                args.output_root,
                seed_indices=args.seed_indices,
                epochs=args.epochs,
                budgets=args.budgets,
                reuse_existing=args.reuse_existing,
            )
        ]
    if args.command == "mpc-quadcopter-trajectory-closed-loop":
        return [
            mpc_quadcopter_trajectory_closed_loop_command(
                args.run_dir,
                budgets=args.budgets,
                trials=args.trials,
                control_horizon=args.control_horizon,
                warm_start=args.warm_start,
            )
        ]
    if args.command == "mpc-quadcopter-reference-ablation":
        return [
            mpc_quadcopter_reference_ablation_command(
                args.run_dir,
                budgets=args.budgets,
                trials=args.trials,
                control_horizon=args.control_horizon,
                transition_steps=args.transition_steps,
            )
        ]
    if args.command == "mpc-quadcopter-generate-rollout-data":
        return [
            mpc_quadcopter_generate_rollout_data_command(
                args.output_dir,
                train_episodes=args.train_episodes,
                validation_episodes=args.validation_episodes,
                test_episodes=args.test_episodes,
                control_horizon=args.control_horizon,
            )
        ]
    if args.command == "mpc-quadcopter-rollout-smoke-train":
        return [
            mpc_quadcopter_rollout_train_command(
                args.run_dir,
                dataset_dir=args.dataset_dir,
                epochs=args.epochs,
                resume=args.resume,
                seed_index=args.seed_index,
                optimizer_horizon=args.optimizer_horizon,
            )
        ]
    if args.command == "mpc-quadcopter-rollout-smoke-evaluate":
        return [
            mpc_quadcopter_rollout_evaluate_command(
                args.run_dir,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            )
        ]
    if args.command == "mpc-quadcopter-rollout-smoke-all":
        return [
            mpc_quadcopter_rollout_train_command(
                args.run_dir,
                dataset_dir=args.dataset_dir,
                epochs=args.epochs,
                resume=args.resume,
                seed_index=args.seed_index,
                optimizer_horizon=args.optimizer_horizon,
            ),
            mpc_quadcopter_rollout_evaluate_command(
                args.run_dir,
                evaluation_split=args.evaluation_split,
                budgets=args.budgets,
            ),
        ]
    if args.command == "mpc-quadcopter-rollout-multiseed":
        return [
            mpc_quadcopter_rollout_multiseed_command(
                args.output_root,
                dataset_dir=args.dataset_dir,
                seed_indices=args.seed_indices,
                epochs=args.epochs,
                budgets=args.budgets,
                reuse_existing=args.reuse_existing,
                optimizer_horizon=args.optimizer_horizon,
                train_only=args.train_only,
            )
        ]
    if args.command == "mpc-quadcopter-nondecaying-train":
        return [
            mpc_quadcopter_nondecaying_train_command(
                args.output_root,
                dataset_dir=args.dataset_dir,
                seed_indices=args.seed_indices,
                epochs=args.epochs,
                optimizer_horizon=args.optimizer_horizon,
            )
        ]
    if args.command == "mpc-quadcopter-lgl2o-compare":
        return [mpc_quadcopter_lgl2o_compare_command(args)]
    if args.command == "mpc-quadcopter-fista-train":
        return [
            mpc_quadcopter_fista_train_command(
                args.run_dir,
                dataset_dir=args.dataset_dir,
                epochs=args.epochs,
                training_horizon=args.training_horizon,
                gamma=args.gamma,
                late_stage_weight=args.late_stage_weight,
                batch_size=args.batch_size,
                seed_index=args.seed_index,
                train_episodes=args.train_episodes,
                validation_episodes=args.validation_episodes,
                threads=args.threads,
                resume=args.resume,
            )
        ]
    if args.command == "mpc-quadcopter-fista-evaluate":
        return [
            mpc_quadcopter_fista_evaluate_command(
                args.run_dir,
                output_dir=args.output_dir,
                budgets=args.budgets,
                episodes=args.episodes,
                control_steps=args.control_steps,
                qp_batch_size=args.qp_batch_size,
                threads=args.threads,
            )
        ]
    if args.command == "mpc-quadcopter-rollout-shift":
        return [
            mpc_quadcopter_rollout_shift_command(
                args.model_root,
                dataset_dir=args.dataset_dir,
                output_dir=args.output_dir,
                evaluation_split=args.evaluation_split,
                seed_indices=args.seed_indices,
                budgets=args.budgets,
                episodes=args.episodes,
                neighbors=args.neighbors,
                bootstrap_replicates=args.bootstrap_replicates,
            )
        ]
    if args.command == "mpc-quadcopter-rollout-shift-association":
        return [
            mpc_quadcopter_rollout_shift_association_command(
                args.diagnostic_dir,
                output_dir=args.output_dir,
                bootstrap_replicates=args.bootstrap_replicates,
                bootstrap_seed=args.bootstrap_seed,
            )
        ]
    if args.command == "mpc-quadcopter-rollout-training-audit":
        return [
            mpc_quadcopter_rollout_training_audit_command(
                args.model_root,
                output_dir=args.output_dir,
                seed_indices=args.seed_indices,
                recent_window=args.recent_window,
            )
        ]
    if args.command == "mpc-quadcopter-trajectory-visualize":
        return [
            mpc_quadcopter_trajectory_visualize_command(
                args.diagnostic_dir,
                output_dir=args.output_dir,
                budgets=args.budgets,
                model_seed=args.model_seed,
                challenge_quantile=args.challenge_quantile,
                challenge_budget=args.challenge_budget,
            )
        ]
    if args.command == "mpc-quadcopter-online-timing":
        return [
            mpc_quadcopter_online_timing_command(
                args.checkpoint,
                dataset_dir=args.dataset_dir,
                output_dir=args.output_dir,
                baseline_budgets=args.baseline_budgets,
                learned_budgets=args.learned_budgets,
                target_learned_budgets=args.target_learned_budgets,
                qp_samples=args.qp_samples,
                repetitions=args.repetitions,
                warmup_repetitions=args.warmup_repetitions,
                closed_loop_episodes=args.closed_loop_episodes,
                control_horizon=args.control_horizon,
                initializations=args.initializations,
            )
        ]
    if args.command == "mpc-quadcopter-test-runtime":
        return [
            mpc_quadcopter_test_runtime_command(
                args.checkpoints,
                dataset_dir=args.dataset_dir,
                split=args.split,
                output_dir=args.output_dir,
                budgets=args.budgets,
                episodes=args.episodes,
                control_horizon=args.control_horizon,
                threads=args.threads,
                warmup_steps=args.warmup_steps,
                resume=args.resume,
                overwrite=args.overwrite,
            )
        ]
    if args.command == "mpc-osqp-residual-smoke":
        return [
            mpc_osqp_residual_smoke_command(
                args.output_dir,
                prediction_horizon=args.prediction_horizon,
                truncated_iterations=args.truncated_iterations,
                train_tasks=args.train_tasks,
                validation_tasks=args.validation_tasks,
                epochs=args.epochs,
                batch_size=args.batch_size,
                hidden_dimension=args.hidden_dimension,
                learning_rate=args.learning_rate,
                threads=args.threads,
            )
        ]
    if args.command == "mpc-osqp-residual-multibudget":
        return [
            mpc_osqp_residual_multibudget_command(
                args.output_dir,
                training_budgets=args.training_budgets,
                evaluation_budgets=args.evaluation_budgets,
                gamma=args.gamma,
                train_tasks=args.train_tasks,
                validation_tasks=args.validation_tasks,
                epochs=args.epochs,
                batch_size=args.batch_size,
                hidden_dimension=args.hidden_dimension,
                timing_repetitions=args.timing_repetitions,
                threads=args.threads,
            )
        ]
    if args.command == "mpc-osqp-raw-primal-smoke":
        return [
            mpc_osqp_raw_primal_smoke_command(
                args.output_dir,
                training_budgets=args.training_budgets,
                evaluation_budgets=args.evaluation_budgets,
                gamma=args.gamma,
                train_tasks=args.train_tasks,
                validation_tasks=args.validation_tasks,
                epochs=args.epochs,
                batch_size=args.batch_size,
                hidden_dimension=args.hidden_dimension,
                feasibility_weight=args.feasibility_weight,
                threads=args.threads,
            )
        ]
    if args.command == "mpc-osqp-recurrent-smoke":
        return [
            mpc_osqp_recurrent_smoke_command(
                args.output_dir,
                prediction_horizon=args.prediction_horizon,
                training_horizon=args.training_horizon,
                evaluation_horizon=args.evaluation_horizon,
                gamma=args.gamma,
                train_tasks=args.train_tasks,
                validation_tasks=args.validation_tasks,
                epochs=args.epochs,
                batch_size=args.batch_size,
                hidden_dimension=args.hidden_dimension,
                learning_rate=args.learning_rate,
                feasibility_weight=args.feasibility_weight,
                threads=args.threads,
            )
        ]
    if args.command == "mpc-osqp-recurrent-closed-loop":
        return [
            mpc_osqp_recurrent_closed_loop_command(
                args.checkpoint,
                args.output_dir,
                budgets=args.budgets,
                actuation=args.actuation,
                trials=args.trials,
                control_horizon=args.control_horizon,
                episode_seed=args.episode_seed,
                disturbance_seed=args.disturbance_seed,
                disturbance_scale=args.disturbance_scale,
                threads=args.threads,
            )
        ]
    if args.command == "mpc-open-loop":
        return [mpc_open_loop_command(args.run_dir, horizon=args.horizon)]
    if args.command == "mpc-closed-loop":
        return [
            mpc_closed_loop_command(
                args.run_dir,
                budgets=args.budgets,
                trials=args.trials,
                control_horizon=args.control_horizon,
                warm_start=args.warm_start,
            )
        ]
    if args.command == "mpc-smoke-all":
        return [
            mpc_train_command(args.run_dir, epochs=args.epochs, resume=args.resume),
            mpc_open_loop_command(
                args.run_dir, horizon=args.open_loop_horizon
            ),
            mpc_closed_loop_command(
                args.run_dir,
                budgets=args.budgets,
                trials=args.trials,
                control_horizon=args.control_horizon,
                warm_start=args.warm_start,
            ),
        ]
    if args.command == "smoke-all":
        return [
            nag_train_command(args.nag_run_dir, epochs=args.epochs, resume=False),
            nag_evaluate_command(args.nag_run_dir, horizon=None),
            mpc_train_command(args.mpc_run_dir, epochs=args.epochs, resume=False),
            mpc_open_loop_command(args.mpc_run_dir, horizon=None),
            mpc_closed_loop_command(
                args.mpc_run_dir,
                budgets=args.budgets,
                trials=args.trials,
                control_horizon=args.control_horizon,
                warm_start=args.warm_start,
            ),
        ]
    raise ValueError(f"Command '{args.command}' does not execute subprocesses.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "list":
        print("Available experiment commands:\n")
        for name, description in COMMAND_DESCRIPTIONS.items():
            print(f"  {name:20s} {description}")
        return
    execute_commands(commands_for_args(args), dry_run=args.dry_run)


if __name__ == "__main__":
    main()

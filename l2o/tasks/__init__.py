"""Optimization task representations."""

from .linear_systems import (
    FixedLinearSystemDataset,
    LinearSystemBatch,
    LinearSystemDistribution,
    collate_linear_system_batch,
    generate_linear_system_batch,
)
from .logistic_regression import (
    BinaryLogisticRegressionTask,
    BatchedLogisticTask,
    EVEN_DIGITS,
    LogisticSpectralConstants,
    MNISTBalancedPartitionFamily,
    FixedLogisticPartitionDataset,
    balanced_digit_partitions,
    build_mnist_balanced_partition_family,
    build_mnist_even_odd_task,
    build_mnist_even_odd_task_from_tensors,
    exact_logistic_spectral_constants,
    make_balanced_partition_splits,
    read_mnist_images,
    read_mnist_labels,
)
from .logistic_oracles import LogisticOracleSolution, solve_logistic_with_lbfgs
from .mpc import (
    FixedMPCDataset,
    LinearMPCProblem,
    MPCBatch,
    collate_mpc_batch,
    generate_mpc_batch,
)
from .mpc_benchmarks import (
    QuadcopterMPCBenchmark,
    QuadcopterTaskDistribution,
    build_quadcopter_mpc_benchmark,
    generate_quadcopter_mpc_batch,
)
from .mpc_oracles import FixedOracleMPCDataset, OracleMPCBatch
from .mpc_rollout_dataset import (
    ROLLOUT_DATASET_SCHEMA_VERSION,
    FixedOracleMPCRolloutDataset,
    dataset_from_rollout_payload,
    estimate_rollout_feature_scales,
    load_rollout_dataset,
)
from .mpc_trajectories import (
    QuadcopterTrajectoryDistribution,
    generate_quadcopter_reference_ablation,
    generate_quadcopter_reference_trajectories,
)

__all__ = [
    "FixedLinearSystemDataset",
    "LinearSystemBatch",
    "LinearSystemDistribution",
    "collate_linear_system_batch",
    "generate_linear_system_batch",
    "BinaryLogisticRegressionTask",
    "BatchedLogisticTask",
    "EVEN_DIGITS",
    "LogisticSpectralConstants",
    "MNISTBalancedPartitionFamily",
    "FixedLogisticPartitionDataset",
    "balanced_digit_partitions",
    "build_mnist_balanced_partition_family",
    "build_mnist_even_odd_task",
    "build_mnist_even_odd_task_from_tensors",
    "exact_logistic_spectral_constants",
    "make_balanced_partition_splits",
    "read_mnist_images",
    "read_mnist_labels",
    "LogisticOracleSolution",
    "solve_logistic_with_lbfgs",
    "FixedMPCDataset",
    "LinearMPCProblem",
    "MPCBatch",
    "collate_mpc_batch",
    "generate_mpc_batch",
    "QuadcopterMPCBenchmark",
    "QuadcopterTaskDistribution",
    "build_quadcopter_mpc_benchmark",
    "generate_quadcopter_mpc_batch",
    "FixedOracleMPCDataset",
    "OracleMPCBatch",
    "ROLLOUT_DATASET_SCHEMA_VERSION",
    "FixedOracleMPCRolloutDataset",
    "dataset_from_rollout_payload",
    "estimate_rollout_feature_scales",
    "load_rollout_dataset",
    "QuadcopterTrajectoryDistribution",
    "generate_quadcopter_reference_ablation",
    "generate_quadcopter_reference_trajectories",
]

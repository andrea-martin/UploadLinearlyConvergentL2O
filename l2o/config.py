"""Typed, validated configurations for the new experiment pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


def _require_positive(name: str, value: int | float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")


def _require_probability(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}.")


@dataclass(frozen=True)
class SeedConfig:
    """Independent random streams used by an experiment."""

    model: int = 10_001
    train_tasks: int = 20_001
    validation_tasks: int = 30_001
    test_tasks: int = 40_001
    dataloader: int = 50_001
    process_noise: int = 60_001

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if value < 0:
                raise ValueError(f"Seed '{name}' must be nonnegative, got {value}.")


@dataclass(frozen=True)
class TrainingConfig:
    """Task-independent meta-training settings."""

    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip_norm: float | None = 1.0
    validation_interval: int = 1
    checkpoint_interval: int = 10
    device: str = "auto"
    dtype: Literal["float32", "float64"] = "float32"
    deterministic_algorithms: bool = True
    progress_interval_updates: int = 10
    quiet: bool = True
    max_optimizer_updates: int | None = None

    def __post_init__(self) -> None:
        _require_positive("epochs", self.epochs)
        _require_positive("batch_size", self.batch_size)
        _require_positive("learning_rate", self.learning_rate)
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative.")
        if self.gradient_clip_norm is not None:
            _require_positive("gradient_clip_norm", self.gradient_clip_norm)
        _require_positive("validation_interval", self.validation_interval)
        _require_positive("checkpoint_interval", self.checkpoint_interval)
        if not self.device:
            raise ValueError("device cannot be empty.")
        _require_positive(
            "progress_interval_updates", self.progress_interval_updates
        )
        if self.max_optimizer_updates is not None:
            _require_positive("max_optimizer_updates", self.max_optimizer_updates)


@dataclass(frozen=True)
class AugmentationModelConfig:
    """Architecture and convergence envelope of the learned augmentation."""

    hidden_size: int = 16
    polynomial_degree: int = 0
    gamma: float = 0.9
    initial_coefficients: tuple[float, ...] = (0.05,)
    learn_initial_state: bool = True
    normalize_features: bool = True

    def __post_init__(self) -> None:
        _require_positive("hidden_size", self.hidden_size)
        if self.polynomial_degree < 0:
            raise ValueError("polynomial_degree must be nonnegative.")
        _require_probability("gamma", self.gamma)
        if len(self.initial_coefficients) != self.polynomial_degree + 1:
            raise ValueError(
                "initial_coefficients must contain polynomial_degree + 1 values."
            )
        if any(value <= 0 for value in self.initial_coefficients):
            raise ValueError("initial_coefficients must be positive.")


@dataclass(frozen=True)
class ConstantAugmentationModelConfig:
    """Matching recurrent architecture with no iteration-dependent envelope."""

    hidden_size: int = 32
    initial_magnitude: float = 0.05
    learn_initial_state: bool = True
    normalize_features: bool = False

    def __post_init__(self) -> None:
        _require_positive("hidden_size", self.hidden_size)
        _require_positive("initial_magnitude", self.initial_magnitude)


@dataclass(frozen=True)
class LinearSystemConfig:
    """Distribution and rollout settings for the linear-system experiment."""

    dimension: int = 66
    train_size: int = 1_024
    validation_size: int = 256
    test_size: int = 256
    rollout_horizon: int = 10_000
    matrix_noise_std: float = 1.0
    rhs_noise_std: float = 0.2
    initial_point_std: float = 1e-4

    def __post_init__(self) -> None:
        for name in (
            "dimension",
            "train_size",
            "validation_size",
            "test_size",
            "rollout_horizon",
        ):
            _require_positive(name, getattr(self, name))
        for name in ("matrix_noise_std", "rhs_noise_std", "initial_point_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative.")


@dataclass(frozen=True)
class MPCConfig:
    """Distribution and rollout settings for the MPC experiment."""

    prediction_horizon: int = 20
    control_horizon: int = 30
    train_size: int = 4_096
    validation_size: int = 512
    test_size: int = 512
    optimizer_horizon: int = 100
    initial_state_std: tuple[float, ...] = (0.5, 0.5)
    process_noise_std: float = 0.005
    input_bound: float = 0.25
    dynamics: tuple[tuple[float, ...], ...] = ((1.0, 1.0), (0.0, 1.0))
    input_matrix: tuple[tuple[float, ...], ...] = ((0.0,), (1.0,))
    state_cost_diagonal: tuple[float, ...] = (1.0, 1.0)
    input_cost_diagonal: tuple[float, ...] = (1.0,)
    terminal_cost_diagonal: tuple[float, ...] = (1.0, 1.0)

    def __post_init__(self) -> None:
        for name in (
            "prediction_horizon",
            "control_horizon",
            "train_size",
            "validation_size",
            "test_size",
            "optimizer_horizon",
        ):
            _require_positive(name, getattr(self, name))
        if not self.initial_state_std:
            raise ValueError("initial_state_std cannot be empty.")
        if any(value < 0 for value in self.initial_state_std):
            raise ValueError("initial_state_std entries must be nonnegative.")
        if self.process_noise_std < 0:
            raise ValueError("process_noise_std must be nonnegative.")
        _require_positive("input_bound", self.input_bound)
        state_dimension = len(self.dynamics)
        if state_dimension == 0 or any(
            len(row) != state_dimension for row in self.dynamics
        ):
            raise ValueError("dynamics must be a nonempty square matrix.")
        if len(self.input_matrix) != state_dimension:
            raise ValueError("input_matrix must have one row per state.")
        input_dimension = len(self.input_matrix[0])
        if input_dimension == 0 or any(
            len(row) != input_dimension for row in self.input_matrix
        ):
            raise ValueError("input_matrix rows must have equal nonzero length.")
        if len(self.initial_state_std) != state_dimension:
            raise ValueError("initial_state_std must have one value per state.")
        if len(self.state_cost_diagonal) != state_dimension:
            raise ValueError("state_cost_diagonal must have one value per state.")
        if len(self.terminal_cost_diagonal) != state_dimension:
            raise ValueError("terminal_cost_diagonal must have one value per state.")
        if len(self.input_cost_diagonal) != input_dimension:
            raise ValueError("input_cost_diagonal must have one value per input.")
        for name in (
            "state_cost_diagonal",
            "input_cost_diagonal",
            "terminal_cost_diagonal",
        ):
            if any(value <= 0 for value in getattr(self, name)):
                raise ValueError(f"{name} entries must be positive.")


@dataclass(frozen=True)
class QuadcopterMPCConfig:
    """Distribution and rollout settings for the quadcopter experiment."""

    prediction_horizon: int = 10
    optimizer_horizon: int = 20
    evaluation_horizon: int = 200
    train_size: int = 512
    validation_size: int = 128
    test_size: int = 128
    train_spread: float = 1.0
    validation_spread: float = 1.0
    test_spread: float = 1.0
    benchmark: str = "osqp_quadcopter_input_bounds"
    task_distribution: str = "bounded_osqp_yaw_v1"

    def __post_init__(self) -> None:
        for name in (
            "prediction_horizon",
            "optimizer_horizon",
            "evaluation_horizon",
            "train_size",
            "validation_size",
            "test_size",
        ):
            _require_positive(name, getattr(self, name))
        for name in ("train_spread", "validation_spread", "test_spread"):
            _require_positive(name, getattr(self, name))
        if self.evaluation_horizon < self.optimizer_horizon:
            raise ValueError(
                "evaluation_horizon must be at least optimizer_horizon."
            )
        if self.benchmark != "osqp_quadcopter_input_bounds":
            raise ValueError(f"Unsupported quadcopter benchmark '{self.benchmark}'.")
        if self.task_distribution != "bounded_osqp_yaw_v1":
            raise ValueError(
                "Unsupported quadcopter task distribution "
                f"'{self.task_distribution}'."
            )


@dataclass(frozen=True)
class QuadcopterRolloutMPCConfig:
    """Training settings for QPs collected from complete MPC episodes."""

    dataset_dir: str
    prediction_horizon: int = 10
    control_horizon: int = 30
    optimizer_horizon: int = 20
    evaluation_horizon: int = 200
    feature_scale_quantile: float = 0.95
    benchmark: str = "osqp_quadcopter_input_bounds"
    task_distribution: str = "osqp_closed_loop_constant_yaw_v1"

    def __post_init__(self) -> None:
        if not self.dataset_dir.strip():
            raise ValueError("dataset_dir cannot be empty.")
        for name in (
            "prediction_horizon",
            "control_horizon",
            "optimizer_horizon",
            "evaluation_horizon",
        ):
            _require_positive(name, getattr(self, name))
        if self.evaluation_horizon < self.optimizer_horizon:
            raise ValueError(
                "evaluation_horizon must be at least optimizer_horizon."
            )
        if not 0.0 < self.feature_scale_quantile <= 1.0:
            raise ValueError("feature_scale_quantile must lie in (0, 1].")
        if self.benchmark != "osqp_quadcopter_input_bounds":
            raise ValueError(f"Unsupported quadcopter benchmark '{self.benchmark}'.")
        if self.task_distribution != "osqp_closed_loop_constant_yaw_v1":
            raise ValueError(
                "Unsupported rollout task distribution "
                f"'{self.task_distribution}'."
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete serializable description of one experiment."""

    name: str
    output_dir: Path
    task: (
        LinearSystemConfig
        | MPCConfig
        | QuadcopterMPCConfig
        | QuadcopterRolloutMPCConfig
    )
    model: AugmentationModelConfig | ConstantAugmentationModelConfig = field(
        default_factory=AugmentationModelConfig
    )
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seeds: SeedConfig = field(default_factory=SeedConfig)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Experiment name cannot be empty.")
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        payload = asdict(self)
        payload["output_dir"] = str(self.output_dir)
        payload["task_type"] = type(self.task).__name__
        return payload

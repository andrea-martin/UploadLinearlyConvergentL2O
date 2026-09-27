"""Task-agnostic meta-training with validation, logging, and exact resume."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, TypeVar

import torch
from torch import nn
from torch.optim import Optimizer

from l2o.config import TrainingConfig
from l2o.metrics import JSONLMetricLogger, MetricRecord

from .checkpointing import load_checkpoint, save_checkpoint

BatchT = TypeVar("BatchT")
RolloutT = TypeVar("RolloutT", bound="HasMetaLoss")


class HasMetaLoss(Protocol):
    meta_loss: torch.Tensor


RolloutFunction = Callable[[nn.Module, BatchT], RolloutT]
MetricFunction = Callable[[RolloutT], Mapping[str, float | torch.Tensor]]
BatchSizeFunction = Callable[[BatchT], int]


@dataclass(frozen=True)
class TrainerState:
    """Serializable progress of a training run."""

    next_epoch: int = 0
    global_step: int = 0
    best_validation_metric: float | None = None

    def __post_init__(self) -> None:
        if self.next_epoch < 0 or self.global_step < 0:
            raise ValueError("Trainer counters must be nonnegative.")
        if (
            self.best_validation_metric is not None
            and not isfinite(self.best_validation_metric)
        ):
            raise ValueError("best_validation_metric must be finite.")


@dataclass(frozen=True)
class FitResult:
    """Final state and artifact locations from :meth:`SharedTrainer.fit`."""

    state: TrainerState
    metrics_path: Path
    latest_checkpoint_path: Path
    best_checkpoint_path: Path | None


def default_metric_fn(result: HasMetaLoss) -> Mapping[str, torch.Tensor]:
    """Report only the differentiable rollout objective."""

    return {"meta_loss": result.meta_loss}


def _default_batch_size(batch: Any) -> int:
    if hasattr(batch, "batch_size"):
        size = int(batch.batch_size)
    elif isinstance(batch, torch.Tensor):
        if batch.ndim == 0:
            raise ValueError("Cannot infer batch size from a scalar tensor.")
        size = batch.shape[0]
    elif isinstance(batch, (tuple, list)) and batch:
        size = _default_batch_size(batch[0])
    else:
        raise TypeError(
            "Cannot infer batch size; supply batch_size_fn to SharedTrainer.fit."
        )
    if size <= 0:
        raise ValueError("Batch size must be positive.")
    return size


def _detached_finite_metrics(
    metrics: Mapping[str, float | torch.Tensor],
) -> dict[str, float]:
    if not metrics:
        raise ValueError("metric_fn returned no metrics.")
    detached: dict[str, float] = {}
    for name, value in metrics.items():
        if not name:
            raise ValueError("Metric names cannot be empty.")
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(f"Metric '{name}' must be scalar.")
            scalar = float(value.detach().cpu())
        else:
            scalar = float(value)
        if not isfinite(scalar):
            raise FloatingPointError(f"Metric '{name}' is nonfinite: {scalar}.")
        detached[name] = scalar
    return detached


def _format_duration(seconds: float) -> str:
    rounded = max(0, int(round(seconds)))
    hours, remainder = divmod(rounded, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class SharedTrainer:
    """A shared outer loop for differentiable optimizer rollouts."""

    def __init__(
        self,
        *,
        model: nn.Module,
        optimizer: Optimizer,
        config: TrainingConfig,
        experiment_config: Mapping[str, Any],
        output_dir: str | Path,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.experiment_config = dict(experiment_config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.latest_checkpoint_path = self.output_dir / "latest.pt"
        self.best_checkpoint_path = self.output_dir / "best.pt"
        self.metric_logger = JSONLMetricLogger(self.metrics_path)

    def _check_gradients(self) -> None:
        missing = []
        nonfinite = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.grad is None:
                missing.append(name)
            elif not torch.isfinite(parameter.grad).all():
                nonfinite.append(name)
        if missing:
            raise RuntimeError(
                "Trainable parameters received no gradients: " + ", ".join(missing)
            )
        if nonfinite:
            raise FloatingPointError(
                "Nonfinite gradients detected in: " + ", ".join(nonfinite)
            )

    def _run_epoch(
        self,
        *,
        loader: Iterable[BatchT],
        rollout_fn: RolloutFunction[BatchT, RolloutT],
        metric_fn: MetricFunction[RolloutT],
        batch_size_fn: BatchSizeFunction[BatchT],
        training: bool,
        epoch: int,
        starting_global_step: int,
    ) -> tuple[dict[str, float], int]:
        self.model.train(training)
        metric_sums: dict[str, float] = {}
        sample_count = 0
        update_count = 0
        total_batches = len(loader) if hasattr(loader, "__len__") else None

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_index, batch in enumerate(loader):
                batch_size = batch_size_fn(batch)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                result = rollout_fn(self.model, batch)
                loss = result.meta_loss
                if loss.numel() != 1:
                    raise ValueError("Rollout meta_loss must be scalar.")
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Nonfinite meta_loss in batch {batch_index}: "
                        f"{float(loss.detach().cpu())}."
                    )

                metrics = _detached_finite_metrics(metric_fn(result))
                if "meta_loss" not in metrics:
                    metrics["meta_loss"] = float(loss.detach().cpu())

                if training:
                    loss.backward()
                    self._check_gradients()
                    if self.config.gradient_clip_norm is not None:
                        preclip_norm = torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            max_norm=self.config.gradient_clip_norm,
                            error_if_nonfinite=True,
                        )
                        metrics["preclip_gradient_norm"] = float(
                            preclip_norm.detach().cpu()
                        )
                    self.optimizer.step()
                    update_count += 1

                    if (
                        not self.config.quiet
                        and (
                            update_count % self.config.progress_interval_updates
                            == 0
                            or (
                                total_batches is not None
                                and batch_index + 1 == total_batches
                            )
                        )
                    ):
                        batch_display = (
                            f"{batch_index + 1}/{total_batches}"
                            if total_batches is not None
                            else str(batch_index + 1)
                        )
                        gradient_text = (
                            f" | grad {metrics['preclip_gradient_norm']:.4g}"
                            if "preclip_gradient_norm" in metrics
                            else ""
                        )
                        print(
                            f"Epoch {epoch + 1}/{self.config.epochs} "
                            f"| batch {batch_display} "
                            f"| step {starting_global_step + update_count} "
                            f"| loss {metrics['meta_loss']:.6g}"
                            f"{gradient_text}",
                            flush=True,
                        )

                for name, value in metrics.items():
                    metric_sums[name] = (
                        metric_sums.get(name, 0.0) + value * batch_size
                    )
                sample_count += batch_size

        if sample_count == 0:
            raise ValueError("Dataloader produced no batches.")
        return (
            {
                name: total / sample_count
                for name, total in metric_sums.items()
            },
            update_count,
        )

    def _save(
        self,
        path: Path,
        *,
        completed_epoch: int,
        state: TrainerState,
        generators: Mapping[str, torch.Generator],
    ) -> None:
        save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            experiment_config=self.experiment_config,
            epoch=completed_epoch,
            global_step=state.global_step,
            best_validation_metric=state.best_validation_metric,
            generators=generators,
            extra={"next_epoch": state.next_epoch},
        )

    def fit(
        self,
        *,
        train_loader: Iterable[BatchT],
        validation_loader: Iterable[BatchT],
        rollout_fn: RolloutFunction[BatchT, RolloutT],
        metric_fn: MetricFunction[RolloutT] = default_metric_fn,
        batch_size_fn: BatchSizeFunction[BatchT] = _default_batch_size,
        generators: Mapping[str, torch.Generator] | None = None,
        resume_from: str | Path | None = None,
    ) -> FitResult:
        """Train through ``config.epochs`` and return the final trainer state."""

        owned_generators = dict(generators or {})
        state = TrainerState()
        if resume_from is not None:
            checkpoint = load_checkpoint(
                resume_from,
                model=self.model,
                optimizer=self.optimizer,
                restore_rng=True,
                generators=owned_generators,
            )
            next_epoch = int(
                checkpoint.get("extra", {}).get(
                    "next_epoch", checkpoint["epoch"] + 1
                )
            )
            state = TrainerState(
                next_epoch=next_epoch,
                global_step=int(checkpoint["global_step"]),
                best_validation_metric=checkpoint["best_validation_metric"],
            )

        if state.next_epoch >= self.config.epochs:
            return FitResult(
                state=state,
                metrics_path=self.metrics_path,
                latest_checkpoint_path=self.latest_checkpoint_path,
                best_checkpoint_path=(
                    self.best_checkpoint_path
                    if self.best_checkpoint_path.exists()
                    else None
                ),
            )

        session_start_epoch = state.next_epoch
        fit_start = perf_counter()
        for epoch in range(state.next_epoch, self.config.epochs):
            if (
                self.config.max_optimizer_updates is not None
                and state.global_step >= self.config.max_optimizer_updates
            ):
                break
            train_start = perf_counter()
            train_metrics, updates = self._run_epoch(
                loader=train_loader,
                rollout_fn=rollout_fn,
                metric_fn=metric_fn,
                batch_size_fn=batch_size_fn,
                training=True,
                epoch=epoch,
                starting_global_step=state.global_step,
            )
            global_step = state.global_step + updates
            self.metric_logger.log(
                MetricRecord(
                    epoch=epoch,
                    global_step=global_step,
                    split="train",
                    metrics=train_metrics,
                    duration_seconds=perf_counter() - train_start,
                )
            )

            best_metric = state.best_validation_metric
            validation_ran = (epoch + 1) % self.config.validation_interval == 0
            improved = False
            if validation_ran:
                validation_start = perf_counter()
                validation_metrics, _ = self._run_epoch(
                    loader=validation_loader,
                    rollout_fn=rollout_fn,
                    metric_fn=metric_fn,
                    batch_size_fn=batch_size_fn,
                    training=False,
                    epoch=epoch,
                    starting_global_step=global_step,
                )
                validation_score = validation_metrics["meta_loss"]
                improved = best_metric is None or validation_score < best_metric
                if improved:
                    best_metric = validation_score
                self.metric_logger.log(
                    MetricRecord(
                        epoch=epoch,
                        global_step=global_step,
                        split="validation",
                        metrics=validation_metrics,
                        duration_seconds=perf_counter() - validation_start,
                    )
                )

            state = TrainerState(
                next_epoch=epoch + 1,
                global_step=global_step,
                best_validation_metric=best_metric,
            )
            if improved:
                self._save(
                    self.best_checkpoint_path,
                    completed_epoch=epoch,
                    state=state,
                    generators=owned_generators,
                )
            if (
                (epoch + 1) % self.config.checkpoint_interval == 0
                or epoch + 1 == self.config.epochs
                or (
                    self.config.max_optimizer_updates is not None
                    and global_step >= self.config.max_optimizer_updates
                )
            ):
                self._save(
                    self.latest_checkpoint_path,
                    completed_epoch=epoch,
                    state=state,
                    generators=owned_generators,
                )
            if not self.config.quiet:
                epoch_duration = perf_counter() - train_start
                elapsed = perf_counter() - fit_start
                completed_epochs = epoch - session_start_epoch + 1
                remaining_epochs = self.config.epochs - epoch - 1
                eta = elapsed / completed_epochs * remaining_epochs
                validation_text = (
                    f" | validation {validation_metrics['meta_loss']:.6g}"
                    if validation_ran
                    else ""
                )
                best_text = (
                    f" | best {state.best_validation_metric:.6g}"
                    if state.best_validation_metric is not None
                    else ""
                )
                print(
                    f"Epoch {epoch + 1} complete "
                    f"| train {train_metrics['meta_loss']:.6g}"
                    f"{validation_text}{best_text} "
                    f"| epoch {epoch_duration:.2f}s "
                    f"| elapsed {_format_duration(elapsed)} "
                    f"| ETA {_format_duration(eta)}",
                    flush=True,
                )
            if (
                self.config.max_optimizer_updates is not None
                and global_step >= self.config.max_optimizer_updates
            ):
                if not self.config.quiet:
                    print(
                        "Reached epoch-boundary optimizer-update cap: "
                        f"requested {self.config.max_optimizer_updates}, "
                        f"completed {global_step}.",
                        flush=True,
                    )
                break

        return FitResult(
            state=state,
            metrics_path=self.metrics_path,
            latest_checkpoint_path=self.latest_checkpoint_path,
            best_checkpoint_path=(
                self.best_checkpoint_path
                if self.best_checkpoint_path.exists()
                else None
            ),
        )

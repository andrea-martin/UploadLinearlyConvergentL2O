"""Deterministic split construction for fixed validation and test sets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, Subset

from .reproducibility import make_generator


@dataclass(frozen=True)
class SplitIndices:
    """Disjoint indices defining a train/validation/test partition."""

    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    def __post_init__(self) -> None:
        groups = {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }
        for name, values in groups.items():
            if any(index < 0 for index in values):
                raise ValueError(f"{name} indices must be nonnegative.")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} contains duplicate indices.")

        if set(self.train) & set(self.validation):
            raise ValueError("train and validation indices overlap.")
        if set(self.train) & set(self.test):
            raise ValueError("train and test indices overlap.")
        if set(self.validation) & set(self.test):
            raise ValueError("validation and test indices overlap.")

    @property
    def total_size(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)

    def to_dict(self) -> dict[str, list[int]]:
        return {
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
        }


def make_split_indices(
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int,
    shuffle: bool = True,
) -> SplitIndices:
    """Create a reproducible, exhaustive partition of consecutive indices."""

    sizes = {
        "train_size": train_size,
        "validation_size": validation_size,
        "test_size": test_size,
    }
    if any(size <= 0 for size in sizes.values()):
        raise ValueError(f"All split sizes must be positive, got {sizes}.")

    total_size = sum(sizes.values())
    if shuffle:
        order = torch.randperm(total_size, generator=make_generator(seed)).tolist()
    else:
        order = list(range(total_size))

    validation_end = train_size + validation_size
    return SplitIndices(
        train=tuple(order[:train_size]),
        validation=tuple(order[train_size:validation_end]),
        test=tuple(order[validation_end:]),
    )


def apply_split(
    dataset: Dataset,
    split: SplitIndices,
) -> tuple[Subset, Subset, Subset]:
    """Apply validated indices to a finite dataset."""

    all_indices = split.train + split.validation + split.test
    if not all_indices:
        raise ValueError("Cannot apply an empty split.")
    if max(all_indices) >= len(dataset):
        raise ValueError(
            f"Split index {max(all_indices)} is outside dataset of length {len(dataset)}."
        )
    return (
        Subset(dataset, split.train),
        Subset(dataset, split.validation),
        Subset(dataset, split.test),
    )

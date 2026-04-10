from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List

import torch
from torch.utils.data import Dataset, Subset


@dataclass
class DatasetSplits:
    """Container for train/val/test subsets."""

    train: Subset
    val: Subset
    test: Subset


def create_splits(
    dataset: Dataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplits:
    """
    Deterministically split a dataset into train/val/test subsets.

    All training, evaluation, and baseline scripts should call this helper so
    they share **exactly the same indices**, which matches the paper's
    requirement for common splits across models.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    num_samples = len(dataset)
    indices: List[int] = list(range(num_samples))

    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(num_samples, generator=g).tolist()

    train_end = int(train_ratio * num_samples)
    val_end = train_end + int(val_ratio * num_samples)

    train_indices = perm[:train_end]
    val_indices = perm[train_end:val_end]
    test_indices = perm[val_end:]

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    test_subset = Subset(dataset, test_indices)

    return DatasetSplits(train=train_subset, val=val_subset, test=test_subset)


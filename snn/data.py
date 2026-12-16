"""MNIST as in-memory tensors, with a fixed train/validation split.

MNIST is small enough (about 200 MB as float32) to keep in memory, which avoids
DataLoader overhead and makes batching trivially reproducible.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torchvision import datasets

NUM_PIXELS = 28 * 28
NUM_CLASSES = 10


@dataclass
class Split:
    x: torch.Tensor  # [N, 784] float32 pixel intensities in [0, 1]
    y: torch.Tensor  # [N] int64 labels 0-9

    def __len__(self) -> int:
        return len(self.y)


def _to_split(ds: datasets.MNIST) -> Split:
    x = ds.data.reshape(len(ds), NUM_PIXELS).float() / 255.0
    return Split(x, ds.targets.long())


def load_mnist(data_dir: str, val_size: int, seed: int = 0) -> tuple[Split, Split, Split]:
    """Return (train, val, test). The validation images come from the official training set.

    The split permutation uses a fixed seed (not the run seed) so every run in an
    experiment validates on the same images.
    """
    full_train = _to_split(datasets.MNIST(data_dir, train=True, download=True))
    test = _to_split(datasets.MNIST(data_dir, train=False, download=True))

    perm = torch.randperm(len(full_train), generator=torch.Generator().manual_seed(seed))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    train = Split(full_train.x[train_idx], full_train.y[train_idx])
    val = Split(full_train.x[val_idx], full_train.y[val_idx])
    return train, val, test


def batches(
    split: Split, batch_size: int, generator: torch.Generator | None = None
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield minibatches. Shuffles when a generator is given; keeps the last partial batch."""
    n = len(split)
    order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield split.x[idx], split.y[idx]

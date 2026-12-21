"""Dataset loading, stratified splitting, forget-set construction and GPU-resident batching.

The three benchmarks are small enough to hold entirely in GPU memory as uint8, so batching
and augmentation are done on-device. This avoids per-epoch DataLoader overhead, which
dominates wall-clock on Windows, and makes the batch sequence a pure function of the seed.

Normalisation statistics are computed on the training split only, so no test information
reaches training. Augmentation is applied during S1/S2 training and disabled during the
impair and repair steps, where random crops and flips would add uncontrolled variation on
top of the noise being isolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torchvision import datasets

from .config import DATA_DIR, DATASETS, DatasetSpec

_TORCHVISION_LOADERS = {
    "cifar10": datasets.CIFAR10,
    "cifar100": datasets.CIFAR100,
    "fashion_mnist": datasets.FashionMNIST,
}


@lru_cache(maxsize=None)
def _load_raw(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loader = _TORCHVISION_LOADERS[name]
    train = loader(root=str(DATA_DIR), train=True, download=True)
    test = loader(root=str(DATA_DIR), train=False, download=True)

    def to_arrays(split):
        images = split.data
        if isinstance(images, torch.Tensor):
            images = images.numpy()
        images = np.asarray(images)
        if images.ndim == 3:
            images = images[:, :, :, None]
        labels = np.asarray(split.targets)
        return images, labels

    train_x, train_y = to_arrays(train)
    test_x, test_y = to_arrays(test)
    return train_x, train_y, test_x, test_y


def stratified_split(labels: np.ndarray, val_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into train/val preserving class balance, fixed by seed."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class = val_size // len(classes)
    val_indices = []
    for cls in classes:
        cls_indices = np.flatnonzero(labels == cls)
        val_indices.append(rng.choice(cls_indices, size=per_class, replace=False))
    val_indices = np.sort(np.concatenate(val_indices))
    mask = np.ones(len(labels), dtype=bool)
    mask[val_indices] = False
    return np.flatnonzero(mask), val_indices


@dataclass
class Subset:
    images: torch.Tensor
    labels: torch.Tensor

    def __len__(self) -> int:
        return self.images.shape[0]


class DataModule:
    """Holds one dataset on-device with fixed splits and normalisation statistics."""

    def __init__(self, name: str, device: torch.device, split_seed: int = 0):
        self.spec: DatasetSpec = DATASETS[name]
        self.name = name
        self.device = device
        self.split_seed = split_seed

        train_x, train_y, test_x, test_y = _load_raw(name)
        train_idx, val_idx = stratified_split(train_y, self.spec.val_size, split_seed)

        def to_device(images, labels):
            tensor = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()
            return Subset(tensor.to(device), torch.from_numpy(labels).long().to(device))

        self.train = to_device(train_x[train_idx], train_y[train_idx])
        self.val = to_device(train_x[val_idx], train_y[val_idx])
        self.test = to_device(test_x, test_y)

        scaled = self.train.images.float().div(255.0)
        self.mean = scaled.mean(dim=(0, 2, 3)).view(1, -1, 1, 1)
        self.std = scaled.std(dim=(0, 2, 3)).view(1, -1, 1, 1).clamp(min=1e-6)
        del scaled

    def normalise(self, images_uint8: torch.Tensor) -> torch.Tensor:
        return (images_uint8.float().div(255.0) - self.mean) / self.std

    def augment(self, images_uint8: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Random crop with 4-pixel reflection padding, plus flip where label-preserving."""
        n, c, h, w = images_uint8.shape
        device = images_uint8.device
        padded = torch.nn.functional.pad(images_uint8.float(), (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (n, 2), generator=generator, device=device)
        rows = offsets[:, 0].view(n, 1, 1, 1) + torch.arange(h, device=device).view(1, 1, h, 1)
        cols = offsets[:, 1].view(n, 1, 1, 1) + torch.arange(w, device=device).view(1, 1, 1, w)
        batch_idx = torch.arange(n, device=device).view(n, 1, 1, 1)
        chan_idx = torch.arange(c, device=device).view(1, c, 1, 1)
        cropped = padded[batch_idx, chan_idx, rows, cols]

        if self.spec.horizontal_flip:
            flip = torch.rand(n, generator=generator, device=device) < 0.5
            cropped = torch.where(flip.view(n, 1, 1, 1), cropped.flip(-1), cropped)

        return (cropped.div(255.0) - self.mean) / self.std

    def class_indices(self, subset: Subset, classes: list[int]) -> torch.Tensor:
        mask = torch.zeros_like(subset.labels, dtype=torch.bool)
        for cls in classes:
            mask |= subset.labels == cls
        return torch.nonzero(mask, as_tuple=True)[0]

    def partition(self, subset: Subset, forget_classes: list[int]) -> tuple[Subset, Subset]:
        forget_idx = self.class_indices(subset, forget_classes)
        mask = torch.ones(len(subset), dtype=torch.bool, device=subset.labels.device)
        mask[forget_idx] = False
        retain_idx = torch.nonzero(mask, as_tuple=True)[0]
        return (
            Subset(subset.images[forget_idx], subset.labels[forget_idx]),
            Subset(subset.images[retain_idx], subset.labels[retain_idx]),
        )

    def retain_subset(
        self,
        forget_classes: list[int],
        seed: int,
        total_size: int | None,
        per_class: int | None,
    ) -> Subset:
        """D_retain_sub, fixed per seed and reused across every noise family."""
        _, retain = self.partition(self.train, forget_classes)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed * 31 + 17)

        if per_class is not None:
            selected = []
            labels_cpu = retain.labels.cpu()
            for cls in torch.unique(labels_cpu).tolist():
                cls_idx = torch.nonzero(labels_cpu == cls, as_tuple=True)[0]
                take = min(per_class, len(cls_idx))
                perm = torch.randperm(len(cls_idx), generator=generator)[:take]
                selected.append(cls_idx[perm])
            indices = torch.cat(selected).to(retain.images.device)
        else:
            size = min(total_size, len(retain))
            indices = torch.randperm(len(retain), generator=generator)[:size].to(retain.images.device)

        return Subset(retain.images[indices], retain.labels[indices])


def forget_class_subsets(
    num_classes: int, forget_count: int, num_subsets: int, seed: int
) -> list[list[int]]:
    """Class subsets drawn once per seed and reused across every noise family and method.

    For the single-class case this yields several different forget classes rather than one,
    so that a noise effect can be separated from a class effect.
    """
    rng = np.random.default_rng(seed * 1009 + forget_count)
    subsets: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(subsets) < num_subsets and attempts < 1000:
        attempts += 1
        choice = tuple(sorted(rng.choice(num_classes, size=forget_count, replace=False).tolist()))
        if choice not in seen:
            seen.add(choice)
            subsets.append(list(choice))
    return subsets


def iterate_batches(subset: Subset, batch_size: int, generator: torch.Generator, shuffle: bool = True):
    n = len(subset)
    device = subset.images.device
    order = (
        torch.randperm(n, generator=generator, device=device)
        if shuffle
        else torch.arange(n, device=device)
    )
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield subset.images[idx], subset.labels[idx]

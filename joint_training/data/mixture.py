"""Dataset mixing, homogeneous batching, and nested collation."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .schema import PHYS_GM_INPUT_KEYS


class UnifiedDataset(Dataset):
    """Concatenate named adapters while retaining source index ranges."""

    def __init__(self, datasets: Mapping[str, Dataset]):
        if not datasets:
            raise ValueError("At least one source dataset is required")
        self.datasets = dict(datasets)
        self.offsets: dict[str, int] = {}
        self.indices_by_source: dict[str, list[int]] = {}
        offset = 0
        for name, dataset in self.datasets.items():
            if len(dataset) <= 0:
                raise ValueError(f"Source dataset is empty: {name}")
            self.offsets[name] = offset
            self.indices_by_source[name] = list(range(offset, offset + len(dataset)))
            offset += len(dataset)
        self.total_length = offset

    def __len__(self) -> int:
        return self.total_length

    def __getitem__(self, index: int) -> Any:
        if index < 0:
            index += self.total_length
        if index < 0 or index >= self.total_length:
            raise IndexError(index)
        for name, dataset in self.datasets.items():
            offset = self.offsets[name]
            if offset <= index < offset + len(dataset):
                sample = dataset[index - offset]
                if sample["dataset_name"] != name:
                    raise ValueError(
                        f"Adapter source mismatch: key={name}, sample={sample['dataset_name']}"
                    )
                return sample
        raise IndexError(index)


class HomogeneousBatchSampler(Sampler[list[int]]):
    """Yield batches from one source at a time.

    Dynamic samples initially use batch size one, while PhysAssets can use a
    larger batch. ``rank`` and ``world_size`` shard complete batches for DDP.
    """

    def __init__(
        self,
        dataset: UnifiedDataset,
        batch_sizes: int | Mapping[str, int],
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.dataset = dataset
        self.batch_sizes = (
            {name: int(batch_sizes) for name in dataset.datasets}
            if isinstance(batch_sizes, int)
            else {name: int(batch_sizes[name]) for name in dataset.datasets}
        )
        if any(value <= 0 for value in self.batch_sizes.values()):
            raise ValueError("Every source batch size must be positive")
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError("Invalid distributed rank/world_size")
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _all_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for source, source_indices in self.dataset.indices_by_source.items():
            indices = list(source_indices)
            if self.shuffle:
                rng.shuffle(indices)
            batch_size = self.batch_sizes[source]
            for start in range(0, len(indices), batch_size):
                batch = indices[start : start + batch_size]
                if len(batch) < batch_size and self.drop_last:
                    continue
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        if self.world_size > 1 and batches:
            remainder = len(batches) % self.world_size
            if remainder:
                if self.drop_last:
                    batches = batches[: len(batches) - remainder]
                else:
                    needed = self.world_size - remainder
                    batches.extend(batches[index % len(batches)] for index in range(needed))
        return batches

    def __iter__(self):
        batches = self._all_batches()
        yield from batches[self.rank :: self.world_size]

    def __len__(self) -> int:
        total = len(self._all_batches())
        return total // self.world_size


def unified_collate(items: Sequence[Any], *, _path: str = "batch") -> Any:
    """Collate nested unified samples without silently padding variable data."""

    if not items:
        raise ValueError("Cannot collate an empty batch")
    first = items[0]
    if first is None:
        if any(item is not None for item in items):
            raise ValueError(f"Mixed None/non-None values at {_path}")
        return None
    if isinstance(first, torch.Tensor):
        if any(not isinstance(item, torch.Tensor) for item in items):
            raise TypeError(f"Mixed tensor/non-tensor values at {_path}")
        shapes = [tuple(item.shape) for item in items]
        if len(set(shapes)) != 1:
            raise ValueError(
                f"Variable tensor shapes at {_path}: {shapes}. "
                "Use batch_size=1 or a future padding policy."
            )
        return torch.stack(list(items))
    if isinstance(first, Mapping):
        keys = tuple(first.keys())
        if any(tuple(item.keys()) != keys for item in items):
            raise ValueError(f"Mapping keys differ at {_path}")
        return {
            key: unified_collate(
                [item[key] for item in items], _path=f"{_path}.{key}"
            )
            for key in keys
        }
    if isinstance(first, bool):
        if any(not isinstance(item, bool) for item in items):
            raise TypeError(f"Mixed bool values at {_path}")
        return torch.tensor(items, dtype=torch.bool)
    if isinstance(first, int):
        return torch.tensor(items, dtype=torch.long)
    if isinstance(first, float):
        return torch.tensor(items, dtype=torch.float32)
    if isinstance(first, str):
        if any(not isinstance(item, str) for item in items):
            raise TypeError(f"Mixed string values at {_path}")
        return list(items)
    if isinstance(first, Sequence):
        if any(not isinstance(item, Sequence) for item in items):
            raise TypeError(f"Mixed sequence values at {_path}")
        return [list(item) for item in items]
    raise TypeError(f"Unsupported collate type at {_path}: {type(first).__name__}")


def extract_physgm_batch(batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Return the flat subset accepted by ``PhysGM.forward``."""

    missing = [key for key in PHYS_GM_INPUT_KEYS if key not in batch]
    if missing:
        raise KeyError(f"Batch is missing PhysGM keys: {missing}")
    return {key: batch[key] for key in PHYS_GM_INPUT_KEYS}


def move_batch_to_device(value: Any, device: torch.device | str) -> Any:
    """Recursively move tensors while preserving metadata lists and strings."""

    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: move_batch_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_batch_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_batch_to_device(item, device) for item in value)
    return value


def build_unified_dataloader(
    datasets: Mapping[str, Dataset] | UnifiedDataset,
    batch_sizes: int | Mapping[str, int],
    *,
    num_workers: int = 0,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
    shuffle: bool = True,
    drop_last: bool = False,
    seed: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, HomogeneousBatchSampler]:
    """Construct the only supported mixed-source DataLoader configuration."""

    unified = datasets if isinstance(datasets, UnifiedDataset) else UnifiedDataset(datasets)
    sampler = HomogeneousBatchSampler(
        unified,
        batch_sizes,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )
    if persistent_workers is None:
        persistent_workers = num_workers > 0
    if persistent_workers and num_workers == 0:
        raise ValueError("persistent_workers requires num_workers > 0")
    loader = DataLoader(
        unified,
        batch_sampler=sampler,
        collate_fn=unified_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    return loader, sampler

"""Class-based construction of homogeneous unified data batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from torch.utils.data import DataLoader, Dataset

from .data.mixture import (
    HomogeneousBatchSampler,
    UnifiedDataset,
    build_unified_dataloader,
)


@dataclass(frozen=True)
class UnifiedDataLoaderConfig:
    num_workers: int = 0
    pin_memory: bool = True
    persistent_workers: bool | None = None
    shuffle: bool = True
    drop_last: bool = False
    seed: int = 0
    rank: int = 0
    world_size: int = 1


class UnifiedDataLoader:
    """Own the unified dataset, homogeneous sampler, and Torch DataLoader."""

    def __init__(
        self,
        datasets: Mapping[str, Dataset] | UnifiedDataset,
        batch_sizes: int | Mapping[str, int],
        config: UnifiedDataLoaderConfig | None = None,
    ):
        self.config = config or UnifiedDataLoaderConfig()
        self.dataset = (
            datasets if isinstance(datasets, UnifiedDataset) else UnifiedDataset(datasets)
        )
        self.loader, self.batch_sampler = build_unified_dataloader(
            self.dataset,
            batch_sizes,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            persistent_workers=self.config.persistent_workers,
            shuffle=self.config.shuffle,
            drop_last=self.config.drop_last,
            seed=self.config.seed,
            rank=self.config.rank,
            world_size=self.config.world_size,
        )

    def set_epoch(self, epoch: int) -> None:
        self.batch_sampler.set_epoch(epoch)

    def __iter__(self):
        return iter(self.loader)

    def __len__(self) -> int:
        return len(self.loader)

    @property
    def torch_loader(self) -> DataLoader:
        return self.loader

    @property
    def sampler(self) -> HomogeneousBatchSampler:
        return self.batch_sampler

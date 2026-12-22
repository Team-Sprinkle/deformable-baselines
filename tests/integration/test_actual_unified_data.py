from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from torch.utils.data import Subset

from joint_training import UnifiedDataLoader, UnifiedDataLoaderConfig
from joint_training.datasets import (
    PreparedDeform360Dataset,
    ReleasedEMPMDataset,
    ReleasedPhysAssetsDataset,
)


pytestmark = pytest.mark.actual_data


def _data_root() -> Path:
    configured = os.environ.get(
        "DEFORMABLE_DATA_ROOT", "/home/ubuntu/data/deformable-baselines"
    )
    root = Path(configured)
    if not root.is_dir():
        pytest.skip(f"Actual deformable data is unavailable: {root}")
    return root


def _actual_datasets(samples_per_source: int = 3):
    root = _data_root()
    physassets = ReleasedPhysAssetsDataset(
        root / "physassets/physassets-scenes.txt",
        resize=64,
    )
    empm = ReleasedEMPMDataset(root / "empm/extracted", resize=64)
    deform360 = PreparedDeform360Dataset(
        root / "deform360_prepared_1pct",
        resize=64,
        num_dynamic_frames=2,
        max_rollout_frames=2,
        select_motion_window=True,
        min_controller_motion_m=1e-5,
        max_controller_object_distance_m=0.02,
    )
    datasets = {
        "physassets": Subset(physassets, range(samples_per_source)),
        "empm": Subset(empm, range(samples_per_source)),
        "deform360": Subset(deform360, range(samples_per_source)),
    }
    return datasets


def test_actual_three_sources_have_expected_lengths() -> None:
    datasets = _actual_datasets()
    assert {name: len(dataset) for name, dataset in datasets.items()} == {
        "physassets": 3,
        "empm": 3,
        "deform360": 3,
    }


def test_actual_nine_samples_pass_unified_loader_contract() -> None:
    datasets = _actual_datasets()
    loader = UnifiedDataLoader(
        datasets,
        {name: 1 for name in datasets},
        UnifiedDataLoaderConfig(
            num_workers=0,
            pin_memory=False,
            shuffle=False,
        ),
    )
    batches = list(loader)
    assert [batch["dataset_name"][0] for batch in batches] == [
        "physassets",
        "physassets",
        "physassets",
        "empm",
        "empm",
        "empm",
        "deform360",
        "deform360",
        "deform360",
    ]
    for batch in batches:
        assert batch["input_images"].shape[0] == 1
        assert batch["input_images"].shape[-2:] == (64, 64)
        assert torch.isfinite(batch["input_images"]).all()
        assert torch.isfinite(batch["input_c2ws"]).all()
        assert 0.0 <= batch["input_images"].min() <= batch["input_images"].max() <= 1.0

    physassets, empm, deform360 = batches[0], batches[3], batches[6]
    assert physassets["supervision"]["has_physics_label"].item()
    assert not physassets["supervision"]["has_trajectory"].item()
    assert empm["supervision"]["has_depth"].item()
    assert not empm["supervision"]["has_trajectory"].item()
    assert deform360["supervision"]["has_trajectory"].item()
    assert deform360["dynamic"]["images"].shape[:3] == (1, 2, 4)
    assert deform360["dynamic"]["masks"].shape[:4] == (1, 2, 4, 1)
    assert 0.0 < deform360["dynamic"]["masks"].mean() < 1.0


def test_actual_deform360_windows_contain_motion_and_aligned_frames() -> None:
    deform360 = _actual_datasets()["deform360"]
    for sample_index in range(len(deform360)):
        sample = deform360[sample_index]
        controller = sample["rollout"]["controller_points_m"]
        object_points = sample["rollout"]["object_points_m"]
        controller_motion = torch.linalg.vector_norm(
            controller[1:] - controller[:-1], dim=-1
        ).max()
        object_motion = torch.linalg.vector_norm(
            object_points[1:] - object_points[:-1], dim=-1
        ).max()
        assert controller_motion > 0
        assert object_motion > 0
        assert sample["dynamic"]["images"].shape[0] == controller.shape[0]
        assert sample["dynamic"]["frame_indices"].shape[0] == controller.shape[0]

"""Hydra-friendly dataset classes with plain constructor arguments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .data import (
    Deform360Dataset,
    Deform360DatasetConfig,
    EMPMDataset,
    EMPMDatasetConfig,
    PhysAssetsDataset,
    PhysAssetsDatasetConfig,
)
from .data.common import ImageTransformConfig
from .data.deform360_scene import Deform360SceneConfig
from .data.empm import EMPMSceneConfig
from .data.material import MaterialTable


class _WithMaterials:
    """Adds ``sample["material"]`` from ``materials``, see ``MaterialTable``. Without it the simulator has to know better."""

    materials: MaterialTable | None = None

    def _set_materials(self, materials: Mapping[str, Mapping[str, float | None]] | None) -> None:
        self.materials = None if materials is None else MaterialTable(materials)

    def __getitem__(self, index: int):
        sample = super().__getitem__(index)
        if self.materials is not None:
            sample["material"] = self.materials[sample["sequence_id"]]
        return sample


class ReleasedPhysAssetsDataset(_WithMaterials, PhysAssetsDataset):
    def __init__(
        self,
        data_list: str | Path,
        num_input_views: int = 4,
        num_target_views: int = 8,
        resize: int = 256,
        target_has_input: bool = True,
        square_crop: bool = True,
        patch_size: int = 16,
        seed: int = 0,
        materials: Mapping[str, Any] | None = None,
    ):
        self._set_materials(materials)
        super().__init__(
            PhysAssetsDatasetConfig(
                data_list=data_list,
                num_input_views=num_input_views,
                num_target_views=num_target_views,
                target_has_input=target_has_input,
                seed=seed,
                image=ImageTransformConfig(
                    resize_height=resize,
                    resize_width=resize,
                    square_crop=square_crop,
                    patch_size=patch_size,
                ),
            )
        )


class ReleasedEMPMDataset(_WithMaterials, EMPMDataset):
    def __init__(
        self,
        root: str | Path,
        num_input_views: int = 3,
        num_target_views: int = 3,
        resize: int = 256,
        trusted_pickle: bool = True,
        rollout_filename: str = "final_data.pkl",
        target_has_input: bool = True,
        square_crop: bool = True,
        patch_size: int = 16,
        seed: int = 0,
        scene: Mapping[str, Any] | None = None,
        materials: Mapping[str, Any] | None = None,
    ):
        self._set_materials(materials)
        root = Path(root)
        sequence_dirs = sorted(
            path for path in root.iterdir() if (path / "metadata.json").is_file()
        )
        super().__init__(
            EMPMDatasetConfig(
                sequence_dirs=sequence_dirs,
                num_input_views=num_input_views,
                num_target_views=num_target_views,
                trusted_pickle=trusted_pickle,
                rollout_filename=rollout_filename,
                target_has_input=target_has_input,
                seed=seed,
                scene=EMPMSceneConfig(**(scene or {})),
                image=ImageTransformConfig(
                    resize_height=resize,
                    resize_width=resize,
                    square_crop=square_crop,
                    patch_size=patch_size,
                ),
            )
        )


class PreparedDeform360Dataset(_WithMaterials, Deform360Dataset):
    def __init__(
        self,
        root: str | Path,
        num_input_views: int = 4,
        num_target_views: int = 4,
        num_dynamic_frames: int = 2,
        max_rollout_frames: int = 2,
        select_motion_window: bool = True,
        min_controller_motion_m: float = 0.0,
        max_controller_object_distance_m: float | None = None,
        rollout_filename: str = "rollout.npz",
        dynamic_frame_stride: int = 1,
        target_has_input: bool = True,
        square_crop: bool = True,
        patch_size: int = 16,
        include_dynamic_masks: bool = True,
        max_samples: int | None = None,
        exclude_sequence_ids: tuple[str, ...] = (),
        cache_samples: bool = False,
        fixed_object_points: int | None = None,
        fixed_controller_points: int | None = None,
        resize: int = 256,
        seed: int = 0,
        include_gripper_geometry: bool = False,
        initial_surface_capacity: int | None = None,
        include_scene: bool = False,
        scene: Mapping[str, Any] | None = None,
        materials: Mapping[str, Any] | None = None,
    ):
        self._set_materials(materials)
        root = Path(root)
        episode_dirs = sorted(path.parent for path in root.rglob(".prepared.json"))
        excluded = set(exclude_sequence_ids)
        episode_dirs = [
            path
            for path in episode_dirs
            if f"{path.parent.name}/{path.name}" not in excluded
        ]
        if min_controller_motion_m > 0:
            episode_dirs = [
                path
                for path in episode_dirs
                if self._controller_motion(path / "rollout.npz")
                >= min_controller_motion_m
            ]
        if max_controller_object_distance_m is not None:
            episode_dirs = [
                path
                for path in episode_dirs
                if self._controller_object_distance(path / "rollout.npz")
                <= max_controller_object_distance_m
            ]
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive")
            episode_dirs = episode_dirs[:max_samples]
        super().__init__(
            Deform360DatasetConfig(
                episode_dirs=episode_dirs,
                num_input_views=num_input_views,
                num_target_views=num_target_views,
                target_has_input=target_has_input,
                num_dynamic_frames=num_dynamic_frames,
                dynamic_frame_stride=dynamic_frame_stride,
                rollout_filename=rollout_filename,
                max_rollout_frames=max_rollout_frames,
                select_motion_window=select_motion_window,
                max_controller_object_distance_m=max_controller_object_distance_m,
                include_dynamic_masks=include_dynamic_masks,
                include_gripper_geometry=include_gripper_geometry,
                initial_surface_capacity=initial_surface_capacity,
                include_scene=include_scene,
                scene=Deform360SceneConfig(**(scene or {})),
                fixed_object_points=fixed_object_points,
                fixed_controller_points=fixed_controller_points,
                seed=seed,
                image=ImageTransformConfig(
                    resize_height=resize,
                    resize_width=resize,
                    square_crop=square_crop,
                    patch_size=patch_size,
                ),
            )
        )
        self.cache_samples = bool(cache_samples)
        self._sample_cache: dict[int, dict] = {}

    def __getitem__(self, index: int):
        normalized_index = index if index >= 0 else len(self) + index
        if self.cache_samples and normalized_index in self._sample_cache:
            return self._sample_cache[normalized_index]
        sample = super().__getitem__(index)
        if self.cache_samples:
            self._sample_cache[normalized_index] = sample
        return sample

    @staticmethod
    def _controller_motion(path: Path) -> float:
        with np.load(path, allow_pickle=False) as data:
            controller = np.asarray(data["controller_points"])
        if controller.shape[0] < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(controller, axis=0), axis=-1).max())

    @staticmethod
    def _controller_object_distance(path: Path) -> float:
        with np.load(path, allow_pickle=False) as data:
            objects = np.asarray(data["object_points"])
            controllers = np.asarray(data["controller_points"])
        minimum = float("inf")
        for object_points, controller_points in zip(objects, controllers):
            object_min, object_max = object_points.min(0), object_points.max(0)
            controller_min = controller_points.min(0)
            controller_max = controller_points.max(0)
            separation = np.maximum(
                np.maximum(object_min - controller_max, controller_min - object_max),
                0.0,
            )
            minimum = min(minimum, float(np.linalg.norm(separation)))
        return minimum

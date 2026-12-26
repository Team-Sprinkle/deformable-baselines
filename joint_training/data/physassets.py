"""PhysAssets adapter that preserves the released PhysGM data semantics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import (
    ImageTransformConfig,
    make_sample,
    physics_targets,
    prepare_views,
    select_views,
)
from .scene import make_scene
from .schema import validate_unified_sample


@dataclass(frozen=True)
class PhysAssetsDatasetConfig:
    data_list: str | Path
    num_input_views: int = 4
    num_target_views: int = 8
    target_has_input: bool = True
    seed: int = 0
    image: ImageTransformConfig = field(default_factory=ImageTransformConfig)
    # PhysAssets has no recorded motion. Its scene is the drop in PhysGM's released template
    # (configs/physical/down_template.json): a unit-sized object 0.75 above a floor, in model units.
    scene_frames: int = 50
    scene_fps: float = 25.0
    gravity: tuple[float, float, float] = (0.0, -0.98, 0.0)
    floor_y: float = -0.75
    floor_friction: float = 1.0


class PhysAssetsDataset(Dataset):
    """Load PhysAssets scene JSON files into the unified PhysGM interface."""

    source_name = "physassets"

    def __init__(self, config: PhysAssetsDatasetConfig):
        self.config = config
        data_list = Path(config.data_list)
        if not data_list.is_file():
            raise FileNotFoundError(f"PhysAssets data list not found: {data_list}")
        self.scene_paths = []
        for line in data_list.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            path = Path(line)
            if not path.is_absolute():
                path = data_list.parent / path
            self.scene_paths.append(path.resolve())
        if not self.scene_paths:
            raise ValueError(f"PhysAssets data list is empty: {data_list}")

    def __len__(self) -> int:
        return len(self.scene_paths)

    def _load_physics(self, scene_dir: Path) -> tuple[int, float, float, dict[str, Any], bool]:
        path = scene_dir / "physical.json"
        if not path.is_file():
            return physics_targets(None, None, None)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return physics_targets(
            payload.get("material"),
            _optional_float(payload.get("E")),
            _optional_float(payload.get("nu")),
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        scene_path = self.scene_paths[index]
        payload = json.loads(scene_path.read_text(encoding="utf-8"))
        frames = payload.get("frames", [])
        if not frames:
            raise ValueError(f"PhysAssets scene has no frames: {scene_path}")
        rng = np.random.default_rng(self.config.seed + index)
        input_indices, target_indices = select_views(
            len(frames),
            self.config.num_input_views,
            self.config.num_target_views,
            target_has_input=self.config.target_has_input,
            rng=rng,
        )

        scene_dir = scene_path.parent
        input_frames = [frames[i] for i in input_indices]
        target_frames = [frames[i] for i in target_indices]
        input_images, input_intr, _ = prepare_views(
            [scene_dir / frame["file_path"] for frame in input_frames],
            [_frame_intrinsic(frame) for frame in input_frames],
            self.config.image,
        )
        test_images, test_intr, _ = prepare_views(
            [scene_dir / frame["file_path"] for frame in target_frames],
            [_frame_intrinsic(frame) for frame in target_frames],
            self.config.image,
        )
        input_c2ws_metric = torch.from_numpy(
            np.stack([np.linalg.inv(np.asarray(frame["w2c"])) for frame in input_frames])
        ).float()
        test_c2ws_metric = torch.from_numpy(
            np.stack([np.linalg.inv(np.asarray(frame["w2c"])) for frame in target_frames])
        ).float()
        physical_class, e_norm, nu_norm, physics, has_physics = self._load_physics(
            scene_dir
        )
        scene_name = str(payload.get("scene_name", scene_dir.name))
        sample = make_sample(
            dataset_name=self.source_name,
            sample_id=scene_name,
            sequence_id=scene_name,
            input_images=input_images,
            input_intr=input_intr,
            input_c2ws_metric=input_c2ws_metric,
            test_images=test_images,
            test_intr=test_intr,
            test_c2ws_metric=test_c2ws_metric,
            input_frame_idx=input_indices,
            test_frame_idx=target_indices,
            physical_class=physical_class,
            e_norm=e_norm,
            nu_norm=nu_norm,
            physics=physics,
            has_physics_label=has_physics,
            camera_names=[str(i) for i in range(len(frames))],
            input_camera_idx=input_indices,
            test_camera_idx=target_indices,
        )
        sample["scene"] = make_scene(
            torch.full((self.config.scene_frames - 1,), 1.0 / self.config.scene_fps), self.config.gravity,
            plane=((0.0, self.config.floor_y, 0.0), (0.0, 1.0, 0.0)), plane_friction=self.config.floor_friction,
        )
        validate_unified_sample(sample)
        return sample


def discover_physassets_scenes(root: str | Path) -> list[Path]:
    """Discover released PhysAssets scene records in deterministic order."""

    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"PhysAssets root not found: {root}")
    scenes = sorted(root.rglob("pose.json"))
    if not scenes:
        raise ValueError(f"No pose.json scenes found below {root}")
    return scenes


def write_physassets_data_list(
    root: str | Path, output: str | Path, *, require_physics: bool = True
) -> dict[str, int]:
    """Write the text manifest consumed by PhysAssetsDataset and upstream PhysGM."""

    scenes = discover_physassets_scenes(root)
    missing_physics = [path for path in scenes if not (path.parent / "physical.json").is_file()]
    selected = [path for path in scenes if path not in missing_physics] if require_physics else scenes
    if not selected:
        raise ValueError("No PhysAssets scenes satisfy the manifest requirements")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for path in selected:
            handle.write(f"{path}\n")
    return {
        "discovered": len(scenes),
        "written": len(selected),
        "missing_physics": len(missing_physics),
    }


def _frame_intrinsic(frame: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [frame["fx"], frame["fy"], frame["cx"], frame["cy"]],
        dtype=np.float64,
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

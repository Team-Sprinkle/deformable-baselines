"""Adapter for released EMPM RGB-D sequences and derived rollout targets."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import (
    ImageTransformConfig,
    load_rollout,
    make_sample,
    physics_targets,
    prepare_views,
    select_views,
    trusted_pickle_load,
)
from .scene import grip_surfaces, make_scene, pushing_surfaces
from .schema import validate_unified_sample


@dataclass(frozen=True)
class EMPMSceneConfig:
    """How the hands and the table touch the objects. Nothing here may depend on the object.

    ``touch_reach_m`` was chosen on the five released recordings.
    """

    gravity: tuple[float, float, float] = (0.0, 0.0, -9.8)
    table_z_m: float = 0.0
    table_friction: float = 1.0  # not measured
    # Clips either start on the table, with visible points up to about 3 cm above it, or held well above it.
    resting_below_m: float = 0.05
    # Tracked hand points this much farther from the object than the hand's closest one also hold it.
    touch_reach_m: float = 0.02
    # Object this close to where a hand point touches it stays with the hand: about half the width of a
    # thumb. Chosen on the same recordings; 7.5 mm loses cloth, 15 mm holds dough that should stretch.
    grip_radius_m: float = 0.0125
    # What a person saw in the first frame of a clip, by clip name. Training labels like touch in Deform360:
    # they shape the simulated scene and must never reach the model.
    #   hold  places on the object pinched by a hand, added to those found by distance
    #   push  tools between hand and object that do not touch it yet: [start, end] of the lower edge
    #         facing the object. They replace the places found by distance.
    contact_labels: Mapping[str, Mapping[str, Sequence]] = field(default_factory=dict)
    push_height_m: float = 0.05
    push_friction: float = 1.0  # not measured


@dataclass(frozen=True)
class EMPMDatasetConfig:
    sequence_dirs: Sequence[str | Path]
    num_input_views: int = 3
    num_target_views: int = 3
    target_has_input: bool = True
    frame_index: int = 0
    rollout_filename: str = "final_data.pkl"
    max_rollout_frames: int | None = None
    trusted_pickle: bool = False
    seed: int = 0
    image: ImageTransformConfig = field(default_factory=ImageTransformConfig)
    scene: EMPMSceneConfig = EMPMSceneConfig()


class EMPMDataset(Dataset):
    """One unified sample per released EMPM interaction sequence."""

    source_name = "empm"

    def __init__(self, config: EMPMDatasetConfig):
        self.config = config
        self.sequence_dirs = [Path(path).resolve() for path in config.sequence_dirs]
        if not self.sequence_dirs:
            raise ValueError("At least one EMPM sequence directory is required")
        missing = [path for path in self.sequence_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"EMPM sequence directories not found: {missing}")

    @classmethod
    def from_root(
        cls, root: str | Path, **kwargs: Any
    ) -> "EMPMDataset":
        root = Path(root)
        sequence_dirs = sorted(
            path for path in root.iterdir() if (path / "metadata.json").is_file()
        )
        return cls(EMPMDatasetConfig(sequence_dirs=sequence_dirs, **kwargs))

    def __len__(self) -> int:
        return len(self.sequence_dirs)

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        return tuple(path.name for path in self.sequence_dirs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sequence_dir = self.sequence_dirs[index]
        metadata = json.loads(
            (sequence_dir / "metadata.json").read_text(encoding="utf-8")
        )
        intrinsics = [np.asarray(value, dtype=np.float64) for value in metadata["intrinsics"]]
        c2ws = np.asarray(
            trusted_pickle_load(
                sequence_dir / "calibrate.pkl", trusted=self.config.trusted_pickle
            ),
            dtype=np.float64,
        )
        if c2ws.shape != (len(intrinsics), 4, 4):
            raise ValueError(
                f"EMPM calibration shape mismatch in {sequence_dir}: {c2ws.shape}"
            )
        frame_count = int(metadata["frame_num"])
        frame_index = self.config.frame_index
        if frame_index < 0:
            frame_index += frame_count
        if frame_index < 0 or frame_index >= frame_count:
            raise IndexError(
                f"EMPM frame {frame_index} out of range for {sequence_dir}"
            )

        rng = np.random.default_rng(self.config.seed + index)
        input_indices, target_indices = select_views(
            len(intrinsics),
            self.config.num_input_views,
            self.config.num_target_views,
            target_has_input=self.config.target_has_input,
            rng=rng,
        )
        input_images, input_intr, input_depth = _prepare_empm_views(
            sequence_dir,
            frame_index,
            input_indices,
            intrinsics,
            self.config.image,
        )
        test_images, test_intr, test_depth = _prepare_empm_views(
            sequence_dir,
            frame_index,
            target_indices,
            intrinsics,
            self.config.image,
        )

        rollout_path = sequence_dir / self.config.rollout_filename
        rollout, has_trajectory = load_rollout(
            rollout_path,
            trusted_pickle=self.config.trusted_pickle,
            fps=float(metadata.get("fps", 30.0)),
            max_frames=self.config.max_rollout_frames,
        )
        physical_class, e_norm, nu_norm, physics, has_physics = physics_targets(
            None, None, None
        )
        camera_names = [
            str(value) for value in metadata.get("serial_numbers", range(len(intrinsics)))
        ]
        sample = make_sample(
            dataset_name=self.source_name,
            sample_id=sequence_dir.name,
            sequence_id=sequence_dir.name,
            input_images=input_images,
            input_intr=input_intr,
            input_c2ws_metric=torch.from_numpy(c2ws[input_indices]).float(),
            test_images=test_images,
            test_intr=test_intr,
            test_c2ws_metric=torch.from_numpy(c2ws[target_indices]).float(),
            input_frame_idx=[frame_index] * len(input_indices),
            test_frame_idx=[frame_index] * len(target_indices),
            physical_class=physical_class,
            e_norm=e_norm,
            nu_norm=nu_norm,
            physics=physics,
            has_physics_label=has_physics,
            rollout=rollout,
            has_trajectory=has_trajectory,
            input_depth_m=input_depth,
            test_depth_m=test_depth,
            camera_names=camera_names,
            input_camera_idx=input_indices,
            test_camera_idx=target_indices,
        )
        if has_trajectory:
            sample["scene"] = empm_scene(rollout, hand_count=2 if sequence_dir.name.startswith("double") else 1, config=self.config.scene,
                                         labels=self.config.scene.contact_labels.get(sequence_dir.name))
        validate_unified_sample(sample)
        return sample


def held_positions(points: torch.Tensor, hands: torch.Tensor, count: int, reach_m: float) -> torch.Tensor:
    """Where the hands hold the object, (T, S, 3): the object point nearest to each touching hand point.

    Two hands are told apart by y, as in the released EMPM trainer. Each place moves with its hand point.
    """
    side = hands[0, :, 1]
    low = side < (side.min() + side.max()) / 2
    gap, nearest = torch.cdist(hands[0], points).min(1)
    touching = torch.zeros_like(low)
    for part in ((~low, low) if count == 2 else (torch.ones_like(low),)):
        touching |= part & (gap <= gap[part].min() + reach_m)
    return points[nearest[touching]] + hands[:, touching] - hands[:1, touching]


def _same_hand(hands: torch.Tensor, place: torch.Tensor, count: int) -> torch.Tensor:
    side = hands[0, :, 1]
    middle = (side.min() + side.max()) / 2
    return (side < middle) == (place[1] < middle) if count == 2 else torch.ones_like(side, dtype=torch.bool)


def pinched_path(hands: torch.Tensor, place: torch.Tensor, reach_m: float = 0.05, tolerance_m: float = 0.005) -> torch.Tensor:
    """Path (T, 3) of a place fixed to a hand (T, H, 3) that turns as well as moves.

    One rigid motion per frame, fitted mostly to the hand points near the place; points that do not
    move rigidly with the others, such as bad tracks, lose their say.
    """
    near = torch.exp(-((hands[0] - place).norm(dim=-1) / reach_m) ** 2) + 1e-4
    weight = near
    for _ in range(5):
        share = (weight / weight.sum())[None, :, None]
        first, now = (hands[:1] * share).sum(1, keepdim=True), (hands * share).sum(1, keepdim=True)
        u, _, vt = torch.linalg.svd(((hands[:1] - first) * share).transpose(1, 2) @ (hands - now))
        flip = torch.eye(3).repeat(len(hands), 1, 1)
        flip[:, 2, 2] = torch.linalg.det(vt.transpose(1, 2) @ u.transpose(1, 2)).sign()
        turn = vt.transpose(1, 2) @ flip @ u.transpose(1, 2)
        error = ((hands[:1] - first) @ turn.transpose(1, 2) + now - hands).norm(dim=-1).mean(0)
        weight = near / (1 + (error / tolerance_m) ** 2)
    return ((place - first[0]) @ turn.transpose(1, 2) + now)[:, 0]


def pushed_faces(points: torch.Tensor, hands: torch.Tensor, count: int, edges, height_m: float) -> dict[str, torch.Tensor]:
    """Upright faces over labelled edges on the table, facing the object and moving with their hand."""
    centers, half_u, half_v, normals = [], [], [], []
    for start, end in torch.tensor([[[float(v) for v in place] for place in edge] for edge in edges]):
        up = torch.tensor([0.0, 0.0, height_m / 2])
        center = (start + end) / 2 + up
        normal = torch.nn.functional.normalize(torch.linalg.cross((end - start) / 2, up, dim=-1), dim=-1)
        normal = normal if (points.mean(0) - center) @ normal > 0 else -normal
        hand = hands[:, _same_hand(hands, center, count)]
        centers.append(center + (hand - hand[:1]).median(1).values)
        for rows, value in ((half_u, (end - start) / 2), (half_v, up), (normals, normal)):
            rows.append(value.expand(len(hands), 3))
    return pushing_surfaces(*(torch.stack(rows, 1) for rows in (centers, half_u, half_v, normals)))


def empm_scene(
    rollout: dict[str, Any], hand_count: int, config: EMPMSceneConfig = EMPMSceneConfig(), labels: Mapping[str, Sequence] | None = None,
) -> dict[str, torch.Tensor]:
    """Hands that touch the object throughout, as in the released solver, over a table."""
    labels = labels or {}
    if unknown := set(labels) - {"hold", "push"}:
        raise ValueError(f"Unknown contact labels {sorted(unknown)}")
    points, hands = rollout["object_points_m"][0], rollout["controller_points_m"]
    if labels.get("push"):
        if labels.get("hold"):
            raise ValueError("A clip is either held or pushed")
        surfaces = pushed_faces(points, hands, hand_count, labels["push"], config.push_height_m)
    else:
        held = [held_positions(points, hands, hand_count, config.touch_reach_m)]
        for label in torch.tensor([[float(v) for v in place] for place in labels.get("hold", ())]):
            place = points[(points - label).norm(dim=-1).argmin()]
            held.append(pinched_path(hands[:, _same_hand(hands, place, hand_count)], place)[:, None])
        surfaces = grip_surfaces(torch.cat(held, 1), config.grip_radius_m)
    return make_scene(
        rollout["timestamps_s"].diff(), config.gravity, plane=((0.0, 0.0, config.table_z_m), (0.0, 0.0, 1.0)),
        surfaces=surfaces,
        underside_depth_m=1.0 if points[:, 2].quantile(0.02) < config.table_z_m + config.resting_below_m else 0.0,
        friction=config.push_friction, plane_friction=config.table_friction,
    )


def _prepare_empm_views(
    sequence_dir: Path,
    frame_index: int,
    camera_indices: Sequence[int],
    intrinsics: Sequence[np.ndarray],
    image_config: ImageTransformConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return prepare_views(
        [sequence_dir / "color" / str(i) / f"{frame_index}.png" for i in camera_indices],
        [intrinsics[i] for i in camera_indices],
        image_config,
        depth_paths=[
            sequence_dir / "depth" / str(i) / f"{frame_index}.npy"
            for i in camera_indices
        ],
    )

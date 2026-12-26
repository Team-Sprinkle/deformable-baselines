"""Deform360 grippers, table and clock in the shared scene format."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .deform360_grippers import load_deform360_grippers
from .scene import face_surfaces, make_scene


@dataclass(frozen=True)
class Deform360SceneConfig:
    """How the recording rig touches the objects. Nothing here may depend on the object."""

    gravity: tuple[float, float, float] = (0.0, -9.8, 0.0)
    # Not recorded, so estimated from thin things lying flat (cords, wristbands, ropes, pipe cleaners):
    # their lowest 1% of points sit between -7 and -10 mm. The cameras, and so the table, never move.
    floor_y_m: float = -0.009
    # Cameras miss the underside, so points this close above the table are taken to rest on it.
    underside_depth_m: float = 0.015
    # Recorded marker distance with nothing between the pads: the median over about 20
    # paper, thread, film and thin-cloth objects among all released episodes.
    closed_opening_m: float = 0.0365
    # In the recordings, material up to about 8 mm past the sensor edge still travels with
    # the pad and then stops abruptly. It covers fingertip pinches and gripper pose error.
    pad_reach_m: float = 0.008
    # Neither friction was measured.
    table_friction: float = 1.0
    pad_friction: float = 1.0


def recorded_times_s(episode: Path, frames: int) -> torch.Tensor:
    from deform360.timestamps import parse_timestamp_file, timestamp_to_microseconds

    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    source = json.loads((episode / "source_metadata.json").read_text(encoding="utf-8")) if "cameras" not in metadata else metadata
    timeline = parse_timestamp_file(episode / str(source["cameras"][0]) / "aligned_timestamps.txt")
    if len(timeline) != frames:
        first = int(metadata["source_start_frame"])
        timeline = timeline[first:first + frames]
    stamps = np.array([timestamp_to_microseconds(value) for value, _ in timeline], dtype=np.int64)
    if len(stamps) != frames or (np.diff(stamps) <= 0).any():
        raise ValueError(f"Recorded timestamps do not match {frames} frames in {episode}")
    return torch.from_numpy((stamps - stamps[0]) / 1e6).float()


def lift_to_table(points: torch.Tensor, floor_y_m: float = Deform360SceneConfig.floor_y_m) -> torch.Tensor:
    """Raise points reconstructed below the table onto it.

    The table is solid, so such points are depth errors, common on plain cloth.
    Left in place, they would start inside the support and be held by it.
    """
    points = points.clone()
    points[..., 1].clamp_(min=floor_y_m)
    return points


def pads_from_grippers(grippers: dict[str, torch.Tensor], closed_opening_m: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad corners (T, 2G, 3, 3) and gaps (T, G).

    The released model clips the opening at 40 mm and lets the pads cross. The
    recorded opening is a marker distance, so the gap differs from it by one
    constant that belongs to the gripper, never to the object.
    """
    corners = grippers["pad_corners_m"].clone()
    axis = grippers["poses_world"][:, :, :3, 0]
    signed = ((corners[:, :, 1, 0] - corners[:, :, 0, 0]) * axis).sum(-1)
    gap = (grippers["openings_m"] - closed_opening_m).clamp_min(2e-4)
    shift = 0.5 * (gap - signed)[..., None, None] * axis[:, :, None]
    corners[:, :, 0] -= shift
    corners[:, :, 1] += shift
    return corners.flatten(1, 2), gap


def deform360_scene(
    episode: str | Path, frame_indices: Sequence[int], total_frames: int, *, gripper_count: int = 2,
    config: Deform360SceneConfig = Deform360SceneConfig(), hold_labels: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Return the scene and the recorded time of each requested frame."""
    episode, index = Path(episode), torch.as_tensor(list(frame_indices), dtype=torch.long)
    times = recorded_times_s(episode, total_frames)[index]
    grippers = load_deform360_grippers(episode, range(total_frames), gripper_count=gripper_count, expected_num_frames=total_frames)
    corners, gap = pads_from_grippers(grippers, config.closed_opening_m)
    valid = grippers["valid_grippers"].repeat_interleave(2)
    # The object still fills the tightest gap of the recording, so that is its thickness in the grip.
    thickness = torch.where(grippers["valid_grippers"], gap.amin(0), 0.0)
    scene = make_scene(
        times.diff(), config.gravity, plane=((0.0, config.floor_y_m, 0.0), (0.0, 1.0, 0.0)),
        surfaces=face_surfaces(corners[index], valid, thickness, config.pad_reach_m), underside_depth_m=config.underside_depth_m,
        friction=config.pad_friction, plane_friction=config.table_friction,
    )
    if hold_labels is not None:
        with np.load(hold_labels, allow_pickle=False) as data:
            held = torch.from_numpy(data["held"])
        if len(held) != total_frames:
            raise ValueError(f"{hold_labels} has {len(held)} frames, the episode has {total_frames}")
        scene["held"] = torch.nn.functional.pad(held[index], (0, gripper_count - held.shape[1]))
    return scene, times - times[0]

"""Deform360 grippers, table and clock in the shared scene format."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .deform360_grippers import load_deform360_grippers
from .deform360_hands import finger_markers, felt, pads_from_markers, touch
from .depth_noise import without_depth_noise
from .scene import UNUSED_PLANE, make_bodies, make_scene

# Side outline of a finger from the released gripper design (umi_tactile.urdf, finger.stl): distance from the
# tip and depth behind the pad face, in metres. The pad ends at the tip and stands 2.1 mm off the finger.
FINGER_OUTLINE_M = ((0.0, 0.0036), (0.010, 0.0096), (0.030, 0.0198), (0.060, 0.0312), (0.1234, 0.0421))


@dataclass(frozen=True)
class Deform360SceneConfig:
    """How the recording rig touches the objects. Nothing here may depend on the object."""

    gravity: tuple[float, float, float] = (0.0, -9.8, 0.0)
    # Not recorded, so estimated from thin things lying flat (cords, wristbands, ropes, pipe cleaners):
    # their lowest 1% of points sit between -7 and -10 mm. The cameras, and so the table, never move.
    floor_y_m: float = -0.009
    # Recorded marker distance with nothing between the pads: the median over about 20
    # paper, thread, film and thin-cloth objects among all released episodes.
    closed_opening_m: float = 0.0365
    # Scatter of the reconstructed points about the bare table.
    depth_noise_m: float = 0.003
    # Everyday objects lying on a table before they are moved: ropes in curves, cloths in wrinkles.
    # 13 of the 41 cameras look up through the transparent table, so the recorded points include the underside.
    underside_hidden: bool = False
    starts_bent: bool = True
    table_friction: float = 1.0  # with the object, not measured
    # Where the pads are: "recorded" as released, off by about 1 cm, or by the "markers" on the fingers (deform360_hands.py).
    pads_from: str = "markers"
    # When a hand feels the object: "none" leaves it open, "tactile" takes it from the pads. A label, never an input of a
    # prediction: new motions have no touch. A clip without a recording of touch feels nothing.
    touch_from: str = "tactile"
    # More roots with OBJECT/episode_N, for camera and tactile videos that are not in the episode itself.
    video_roots: tuple[str, ...] = ()

    def __post_init__(self):
        if self.pads_from not in {"recorded", "markers"} or self.touch_from not in {"none", "tactile"}:
            raise ValueError("pads_from must be 'recorded' or 'markers', and touch_from 'none' or 'tactile'")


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


def smooth_first_frame(points: torch.Tensor, visible: torch.Tensor, noise_m: float = Deform360SceneConfig.depth_noise_m) -> torch.Tensor:
    """Take the depth error of the first frame off the points (T, N, 3), which keep their recorded motion."""
    first, seen = points[0], visible[0].bool()
    clean = first.clone()
    clean[seen] = without_depth_noise(first[seen], noise_m)
    return points + (clean - first)


def velocity_from_before(points: torch.Tensor, valid: torch.Tensor, times_s: torch.Tensor, frame: int) -> torch.Tensor:
    """Velocity (N, 3) with which the points (T, N, 3) arrive at ``frame``, from the frame before it alone.

    It never looks ahead, so it gives away nothing of the motion to predict. Zero at the start of the recording.
    A point that was not seen in both frames takes the velocity of the nearest one that was.
    """
    if frame == 0:
        return torch.zeros_like(points[0])
    velocity = (points[frame] - points[frame - 1]) / float(times_s[frame] - times_s[frame - 1])
    seen = (valid[frame] & valid[frame - 1]).nonzero()[:, 0]
    if not len(seen):
        return torch.zeros_like(points[0])
    missing = torch.ones(len(velocity), dtype=torch.bool)
    missing[seen] = False
    if missing.any():
        nearest = torch.cat([torch.cdist(part, points[frame, seen]).argmin(1) for part in points[frame, missing].split(1024)])
        velocity[missing] = velocity[seen[nearest]]
    return velocity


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


def finger_planes(half_length: torch.Tensor, half_width: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
    """Planes (G, K, 4) of the fingers behind their pads, in frames centred on the pad face.

    x runs to the tip and y across the pad. ``facing`` (G,) is +1 where z points out of the pad, else -1.
    """
    zero, one = torch.zeros_like(facing), torch.ones_like(facing)
    planes = [
        (one, zero, zero, half_length), (zero, one, zero, half_width), (zero, -one, zero, half_width),
        (-one, zero, zero, FINGER_OUTLINE_M[-1][0] - half_length), (zero, zero, facing, zero),
    ]
    for (start, depth), (end, deeper) in zip(FINGER_OUTLINE_M, FINGER_OUTLINE_M[1:]):
        slope = (deeper - depth) / (end - start)
        size = (1 + slope**2) ** 0.5
        planes.append((slope / size * one, zero, -facing / size, (depth + slope * (half_length - start)) / size))
    return torch.stack([torch.stack(plane, -1) for plane in planes], 1)


def deform360_scene(
    episode: str | Path, frame_indices: Sequence[int], total_frames: int, *, gripper_count: int = 2,
    config: Deform360SceneConfig = Deform360SceneConfig(),
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Return the scene and the recorded time of each requested frame."""
    episode, index = Path(episode), torch.as_tensor(list(frame_indices), dtype=torch.long)
    times = recorded_times_s(episode, total_frames)[index]
    grippers = load_deform360_grippers(episode, range(total_frames), gripper_count=gripper_count, expected_num_frames=total_frames)
    corners, gap = pads_from_grippers(grippers, config.closed_opening_m)
    valid = grippers["valid_grippers"]
    first, half_u, half_v = corners[:, :, 0], *(0.5 * (corners[:, :, k] - corners[:, :, 0]) for k in (1, 2))
    face = first + half_u + half_v
    # The finger lies behind the face of its pad, away from the opposite one.
    normal = torch.nn.functional.normalize(torch.linalg.cross(half_u, half_v, dim=-1), dim=-1)
    opposite = face[:, torch.arange(face.shape[1]) ^ 1]
    normal = torch.where(((opposite - face) * normal).sum(-1, keepdim=True) >= 0, normal, -normal)
    long, wide = (torch.nn.functional.normalize(half, dim=-1) for half in (half_u, half_v))
    wide = torch.linalg.cross(normal, long, dim=-1) * (torch.linalg.cross(normal, long, dim=-1) * wide).sum(-1, keepdim=True).sign()
    third = torch.linalg.cross(long, wide, dim=-1)
    rotation = torch.stack((long, wide, third), -1)
    facing = (third * normal).sum(-1)[0].sign()
    planes = finger_planes(half_u[0].norm(dim=-1), half_v[0].norm(dim=-1), facing)
    if config.pads_from == "markers":
        rotation, face = pads_from_markers(finger_markers(episode, total_frames, config.video_roots), rotation, face, facing, valid)
    planes[~valid.repeat_interleave(2)] = torch.tensor(UNUSED_PLANE)
    rotation[:, ~valid.repeat_interleave(2)] = torch.eye(3)
    scene = make_scene(
        times.diff(), config.gravity, plane=((0.0, config.floor_y_m, 0.0), (0.0, 1.0, 0.0)),
        bodies=make_bodies(rotation[index], face[index], planes),
        underside_hidden=config.underside_hidden, plane_friction=config.table_friction,
        starts_bent=config.starts_bent,
    )
    if config.touch_from == "tactile":
        scene["body_felt"] = felt(*touch(episode, int(valid.sum()), config.video_roots), total_frames, len(valid))[index]
        scene["body_pad"] = torch.stack((half_u[0].norm(dim=-1), half_v[0].norm(dim=-1), facing), -1)
    return scene, times - times[0]

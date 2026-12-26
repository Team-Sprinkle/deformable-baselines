"""The physical scene every dataset hands to the simulator.

Datasets translate whatever they recorded into this one format, in metres,
seconds and their own world axes. Faces come in opposing pairs (0,1), (2,3), ...
Nothing here or below it may depend on which dataset produced the scene.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

FACE, SPHERE, GRIP, UNUSED = 0, 1, 2, -1
SCENE_KEYS = (
    "intervals_s", "gravity", "plane_point", "plane_normal",
    "center", "half_u", "half_v", "normal", "radius", "kind", "pair_thickness_m", "underside_depth_m",
    "friction", "plane_friction",
)


def make_scene(
    intervals_s: torch.Tensor, gravity, *, plane: tuple | None = None, surfaces: Mapping[str, torch.Tensor] | None = None,
    underside_depth_m: float = 0.0, friction: float = 0.0, plane_friction: float = 0.0,
) -> dict[str, torch.Tensor]:
    """``plane`` is (point, unit normal) of a fixed support, or None without one.

    Cameras rarely see the underside. Where the lowest point is less than ``underside_depth_m``
    above the support, the object is taken to rest on it there.

    ``friction`` is that of the faces and spheres, ``plane_friction`` that of the support.
    """
    intervals_s = torch.as_tensor(intervals_s, dtype=torch.float32)
    point, normal = plane if plane is not None else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    empty = torch.zeros(len(intervals_s) + 1, 0, 3)
    surfaces = surfaces if surfaces is not None else {
        **{name: empty for name in ("center", "half_u", "half_v", "normal")},
        "radius": torch.zeros(0), "kind": torch.zeros(0, dtype=torch.long), "pair_thickness_m": torch.zeros(0),
    }
    return {
        "intervals_s": intervals_s,
        "gravity": torch.tensor([float(v) for v in gravity], dtype=torch.float32),
        "plane_point": torch.tensor(point, dtype=torch.float32),
        "plane_normal": torch.tensor(normal, dtype=torch.float32),
        "underside_depth_m": torch.tensor(float(underside_depth_m)),
        "friction": torch.full((len(surfaces["kind"]),), float(friction)),
        "plane_friction": torch.tensor(float(plane_friction)),
        **surfaces,
    }


def face_surfaces(corners: torch.Tensor, valid: torch.Tensor, pair_thickness_m: torch.Tensor, tolerance_m: float = 0.0015):
    """Rectangles from (T, S, 3, 3) corners: one corner and the ends of its two edges."""
    edge_u, edge_v = corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0]
    center = corners[:, :, 0] + 0.5 * (edge_u + edge_v)
    normal = torch.nn.functional.normalize(torch.linalg.cross(edge_u, edge_v, dim=-1), dim=-1)
    other = torch.arange(corners.shape[1]) ^ 1
    normal = torch.where(((center[:, other] - center) * normal).sum(-1, keepdim=True) >= 0, normal, -normal)
    return {
        "center": center, "half_u": 0.5 * edge_u, "half_v": 0.5 * edge_v, "normal": normal,
        "radius": torch.full((corners.shape[1],), tolerance_m),
        "kind": torch.where(valid, FACE, UNUSED).long(), "pair_thickness_m": pair_thickness_m,
    }


def pushing_surfaces(center: torch.Tensor, half_u: torch.Tensor, half_v: torch.Tensor, normal: torch.Tensor, tolerance_m: float = 0.002):
    """Single faces (T, K, 3) that push and rub but never grasp: each is paired with an unused one."""
    twice = lambda value: value.repeat_interleave(2, dim=1)
    count = center.shape[1]
    return {
        "center": twice(center), "half_u": twice(half_u), "half_v": twice(half_v), "normal": twice(normal),
        "radius": torch.full((2 * count,), tolerance_m),
        "kind": torch.tensor([FACE, UNUSED]).repeat(count), "pair_thickness_m": torch.zeros(count),
    }


def sphere_surfaces(points: torch.Tensor, radius_m: float):
    """Tracked points (T, S, 3) of a surface whose orientation was not recorded."""
    zeros = torch.zeros_like(points)
    return {
        "center": points, "half_u": zeros, "half_v": zeros, "normal": zeros,
        "radius": torch.full((points.shape[1],), float(radius_m)),
        "kind": torch.full((points.shape[1],), SPHERE), "pair_thickness_m": torch.zeros(points.shape[1] // 2),
    }


def grip_surfaces(points: torch.Tensor, radius_m: float):
    """Points (T, S, 3) where hands touch the object: what is within the radius in the first frame stays with them."""
    return {**sphere_surfaces(points, radius_m), "kind": torch.full((points.shape[1],), GRIP)}


def validate_scene(scene: Mapping[str, Any], frames: int | None = None) -> None:
    missing = [key for key in SCENE_KEYS if key not in scene]
    if missing:
        raise KeyError(f"scene is missing keys: {missing}")
    count, surfaces = scene["center"].shape[:2]
    if frames is not None and count != frames:
        raise ValueError(f"scene has {count} frames, the trajectory has {frames}")
    shapes = {
        "intervals_s": (count - 1,), "gravity": (3,), "plane_point": (3,), "plane_normal": (3,), "radius": (surfaces,),
        "kind": (surfaces,), "pair_thickness_m": (surfaces // 2,), "underside_depth_m": (),
        "friction": (surfaces,), "plane_friction": (),
        **{key: (count, surfaces, 3) for key in ("center", "half_u", "half_v", "normal")},
    }
    if "held" in scene:
        shapes["held"] = (count, surfaces // 2)
    for key, shape in shapes.items():
        if tuple(scene[key].shape) != shape:
            raise ValueError(f"scene.{key} must have shape {shape}, got {tuple(scene[key].shape)}")
        if not torch.isfinite(scene[key].float()).all():
            raise ValueError(f"scene.{key} contains NaN or Inf")
    if (scene["intervals_s"] <= 0).any():
        raise ValueError("scene.intervals_s must be positive")
    if any((scene[key] < 0).any() for key in ("friction", "plane_friction")):
        raise ValueError("scene friction must not be negative")

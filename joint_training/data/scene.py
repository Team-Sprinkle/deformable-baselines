"""The physical scene every dataset hands to the simulator.

Datasets translate whatever they recorded into this one format, in metres,
seconds and their own world axes. Whatever moves the object, a hand or a gripper, is a
set of convex rigid bodies; they and the support follow one contact law and differ
only in friction and in the force that presses the object on.
Nothing here or below it may depend on which dataset produced the scene.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

SCENE_KEYS = (
    "intervals_s", "gravity", "plane_point", "plane_normal", "plane_friction", "underside_hidden", "starts_bent",
    "body_rotation", "body_position", "body_planes", "body_index", "friction", "force_n", "grip_parts", "grip_half_m",
)
UNUSED_PLANE = (0.0, 0.0, 0.0, -1.0)  # no place satisfies it


def make_scene(
    intervals_s: torch.Tensor, gravity, *, plane: tuple | None = None, bodies: Mapping[str, torch.Tensor] | None = None,
    underside_hidden: bool = False, plane_friction: float = 0.0, starts_bent: bool = False,
) -> dict[str, torch.Tensor]:
    """``plane`` is (point, unit normal) of a fixed support, or None without one.

    ``underside_hidden`` says that all cameras look at the object from above, so that its lower part
    has to be completed (``particle_fill.py``). It needs a support, which gives the direction up.

    ``starts_bent`` says that the first frame is not the natural shape: thin objects lie there bent or
    wrinkled, held by friction, and are straight or flat by themselves (``rest_shape.py``).

    ``bodies`` comes from ``make_bodies``. ``plane_friction`` is that of the support.
    """
    intervals_s = torch.as_tensor(intervals_s, dtype=torch.float32)
    if underside_hidden and plane is None:
        raise ValueError("A hidden underside needs a support plane")
    point, normal = plane if plane is not None else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    if bodies is None:
        bodies = make_bodies(torch.zeros(len(intervals_s) + 1, 0, 3, 3), torch.zeros(len(intervals_s) + 1, 0, 3), torch.zeros(0, 1, 4), 0.0, 0.0)
    return {
        "intervals_s": intervals_s,
        "gravity": torch.tensor([float(v) for v in gravity], dtype=torch.float32),
        "plane_point": torch.tensor(point, dtype=torch.float32),
        "plane_normal": torch.tensor(normal, dtype=torch.float32),
        "underside_hidden": torch.tensor(bool(underside_hidden)),
        "starts_bent": torch.tensor(bool(starts_bent)),
        "plane_friction": torch.tensor(float(plane_friction)),
        **bodies,
    }


def box_planes(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Planes (G, 6, 4) of boxes between two corners (G, 3)."""
    normals = torch.cat((-torch.eye(3), torch.eye(3))).expand(len(low), 6, 3)
    return torch.cat((normals, torch.cat((-low, high), 1)[..., None]), -1)


def make_bodies(
    rotation: torch.Tensor, position: torch.Tensor, planes: torch.Tensor, friction: float, force_n: float | torch.Tensor,
    index: torch.Tensor | None = None, grips: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Convex parts: poses (T, G, 3, 3) and (T, G, 3), and planes (G, K, 4) in the frame of each part.

    ``index`` (G,) tells which body each part belongs to; without it each is a body of its own.

    ``friction`` is the Coulomb coefficient with the object and ``force_n`` the total force in newtons
    with which a body is pressed on it, one value or (T, G), however little of it touches.

    ``grips`` are the pairs of parts (H, 2) that close on the object from both sides, with their positions in
    the middle of the closing faces, z of the first along the closing direction, and the half sizes (H, 2) of
    those faces along its x and y. What fills the gap between them moves with them. A pair of -1 is unused.
    """
    count = position.shape[1]
    parts, half = grips if grips is not None else (torch.zeros(0, 2, dtype=torch.long), torch.zeros(0, 2))
    return {
        "body_rotation": rotation, "body_position": position, "body_planes": planes,
        "body_index": torch.arange(count) if index is None else index,
        "friction": torch.full((count,), float(friction)), "force_n": torch.as_tensor(force_n, dtype=torch.float32).expand(position.shape[:2]).clone(),
        "grip_parts": parts, "grip_half_m": half,
    }


def validate_scene(scene: Mapping[str, Any], frames: int | None = None) -> None:
    missing = [key for key in SCENE_KEYS if key not in scene]
    if missing:
        raise KeyError(f"scene is missing keys: {missing}")
    count, bodies = scene["body_position"].shape[:2]
    if frames is not None and count != frames:
        raise ValueError(f"scene has {count} frames, the trajectory has {frames}")
    shapes = {
        "intervals_s": (count - 1,), "gravity": (3,), "plane_point": (3,), "plane_normal": (3,), "plane_friction": (), "underside_hidden": (), "starts_bent": (),
        "body_rotation": (count, bodies, 3, 3), "body_position": (count, bodies, 3), "body_planes": (bodies, scene["body_planes"].shape[1], 4),
        "body_index": (bodies,), "friction": (bodies,), "force_n": (count, bodies),
        "grip_parts": (len(scene["grip_parts"]), 2), "grip_half_m": (len(scene["grip_parts"]), 2),
    }
    for key, shape in shapes.items():
        if tuple(scene[key].shape) != shape:
            raise ValueError(f"scene.{key} must have shape {shape}, got {tuple(scene[key].shape)}")
        if not torch.isfinite(scene[key].float()).all():
            raise ValueError(f"scene.{key} contains NaN or Inf")
    if (scene["intervals_s"] <= 0).any():
        raise ValueError("scene.intervals_s must be positive")
    if scene["plane_friction"] < 0 or (scene["friction"] < 0).any() or (scene["force_n"] < 0).any():
        raise ValueError("Scene friction and force must not be negative")

"""Validation and constants for the unified PhysGM data contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .scene import validate_scene

PHYS_GM_INPUT_KEYS = (
    "input_images",
    "input_intr",
    "input_c2ws",
    "test_images",
    "test_intr",
    "test_c2ws",
    "pos_avg_inv",
    "scene_scale",
    "physical_class",
    "E",
    "nu",
)

SUPERVISION_KEYS = (
    "has_rendering",
    "has_physics_label",
    "has_trajectory",
    "has_depth",
    "has_tactile",
)


def _shape(tensor: torch.Tensor, expected_rank: int, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != expected_rank:
        raise ValueError(
            f"{name} must have rank {expected_rank}, got {tuple(tensor.shape)}"
        )


def _finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf")


def validate_unified_sample(sample: Mapping[str, Any]) -> None:
    """Fail early when an adapter violates the shared unbatched interface."""

    missing = [key for key in PHYS_GM_INPUT_KEYS if key not in sample]
    if missing:
        raise KeyError(f"Unified sample is missing PhysGM keys: {missing}")

    for key in ("dataset_name", "sample_id", "sequence_id"):
        if key not in sample or not isinstance(sample[key], str):
            raise TypeError(f"{key} must be a string")

    _shape(sample["input_images"], 4, "input_images")
    _shape(sample["test_images"], 4, "test_images")
    _shape(sample["input_intr"], 2, "input_intr")
    _shape(sample["test_intr"], 2, "test_intr")
    _shape(sample["input_c2ws"], 3, "input_c2ws")
    _shape(sample["test_c2ws"], 3, "test_c2ws")
    _shape(sample["pos_avg_inv"], 2, "pos_avg_inv")

    input_views, input_channels, height, width = sample["input_images"].shape
    target_views, target_channels, target_height, target_width = sample[
        "test_images"
    ].shape
    if input_channels != 4 or target_channels != 4:
        raise ValueError("Unified images must be RGBA with four channels")
    if (height, width) != (target_height, target_width):
        raise ValueError("Input and target image sizes must match")
    if sample["input_intr"].shape != (input_views, 4):
        raise ValueError("input_intr must have shape (V_in,4)")
    if sample["test_intr"].shape != (target_views, 4):
        raise ValueError("test_intr must have shape (V_target,4)")
    if sample["input_c2ws"].shape != (input_views, 4, 4):
        raise ValueError("input_c2ws must have shape (V_in,4,4)")
    if sample["test_c2ws"].shape != (target_views, 4, 4):
        raise ValueError("test_c2ws must have shape (V_target,4,4)")
    if sample.get("input_camera_idx", torch.empty(0)).shape != (input_views,):
        raise ValueError("input_camera_idx must have shape (V_in,)")
    if sample.get("test_camera_idx", torch.empty(0)).shape != (target_views,):
        raise ValueError("test_camera_idx must have shape (V_target,)")
    if len(sample.get("input_camera_names", [])) != input_views:
        raise ValueError("input_camera_names must match V_in")
    if len(sample.get("test_camera_names", [])) != target_views:
        raise ValueError("test_camera_names must match V_target")
    if sample["pos_avg_inv"].shape != (4, 4):
        raise ValueError("pos_avg_inv must have shape (4,4)")

    for key in (
        "input_images",
        "test_images",
        "input_intr",
        "test_intr",
        "input_c2ws",
        "test_c2ws",
        "pos_avg_inv",
        "scene_scale",
        "E",
        "nu",
    ):
        _finite(sample[key], key)

    metric = sample.get("metric")
    if not isinstance(metric, Mapping):
        raise TypeError("metric must be a mapping")
    for key in (
        "input_c2ws",
        "test_c2ws",
        "world_to_model",
        "model_to_world",
    ):
        if key not in metric:
            raise KeyError(f"metric is missing {key}")
        _finite(metric[key], f"metric.{key}")
    if metric["input_c2ws"].shape != (input_views, 4, 4):
        raise ValueError("metric.input_c2ws must have shape (V_in,4,4)")
    if metric["test_c2ws"].shape != (target_views, 4, 4):
        raise ValueError("metric.test_c2ws must have shape (V_target,4,4)")
    if metric["world_to_model"].shape != (4, 4):
        raise ValueError("metric.world_to_model must have shape (4,4)")
    if metric["model_to_world"].shape != (4, 4):
        raise ValueError("metric.model_to_world must have shape (4,4)")

    supervision = sample.get("supervision")
    if not isinstance(supervision, Mapping):
        raise TypeError("supervision must be a mapping")
    missing_supervision = [
        key for key in SUPERVISION_KEYS if key not in supervision
    ]
    if missing_supervision:
        raise KeyError(f"supervision is missing keys: {missing_supervision}")
    if any(not isinstance(supervision[key], bool) for key in SUPERVISION_KEYS):
        raise TypeError("Unbatched supervision flags must be bool")

    rollout = sample.get("rollout")
    if sample.get("scene") is not None:
        validate_scene(sample["scene"], rollout["object_points_m"].shape[0] if supervision["has_trajectory"] else None)
    if supervision["has_trajectory"]:
        if not isinstance(rollout, Mapping):
            raise TypeError("rollout must be a mapping when trajectory exists")
        required = (
            "object_points_m",
            "point_visibility",
            "motion_valid",
            "controller_points_m",
            "timestamps_s",
        )
        missing_rollout = [key for key in required if rollout.get(key) is None]
        if missing_rollout:
            raise KeyError(f"rollout is missing trajectory keys: {missing_rollout}")
        _shape(rollout["object_points_m"], 3, "rollout.object_points_m")
        _shape(rollout["point_visibility"], 2, "rollout.point_visibility")
        _shape(rollout["motion_valid"], 2, "rollout.motion_valid")
        _shape(rollout["controller_points_m"], 3, "rollout.controller_points_m")
        _shape(rollout["timestamps_s"], 1, "rollout.timestamps_s")
        time_steps, points, xyz = rollout["object_points_m"].shape
        if xyz != 3:
            raise ValueError("rollout.object_points_m must end with xyz=3")
        if rollout["point_visibility"].shape != (time_steps, points):
            raise ValueError("point_visibility must match object_points_m")
        if rollout["motion_valid"].shape != (time_steps, points):
            raise ValueError("motion_valid must match object_points_m")
        if rollout["controller_points_m"].shape[0] != time_steps:
            raise ValueError("controller_points_m must share the trajectory length")
        if rollout["timestamps_s"].shape[0] != time_steps:
            raise ValueError("timestamps_s must share the trajectory length")
        for key in ("object_points_m", "controller_points_m", "timestamps_s"):
            _finite(rollout[key], f"rollout.{key}")
        surface = rollout.get("initial_surface_m")
        if surface is not None:
            mask = rollout["initial_surface_mask"]
            if surface.shape != (points, 3) or mask.shape != (points,):
                raise ValueError("Initial surface must share the tracked point indices")
            if mask.dtype != torch.bool or not mask.any() or not mask[0]:
                raise ValueError("Initial surface must begin with a valid point and use a boolean mask")
            _finite(surface, "rollout.initial_surface_m")
            if not torch.equal(surface, rollout["object_points_m"][0]):
                raise ValueError("Initial surface must match the positions at the start of the tracked trajectory")

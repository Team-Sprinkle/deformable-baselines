"""Shared image, camera, physics, and rollout conversion helpers."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


MATERIAL_TO_CLASS = {
    "Wood": 0,
    "Metal": 1,
    "Plastic": 2,
    "Glass": 3,
    "Fabric": 4,
    "Leather": 5,
    "Ceramic": 6,
    "Stone": 7,
    "Rubber": 8,
    "Paper": 9,
    "Sand": 10,
    "Snow": 11,
    "Plasticine": 12,
    "Foam": 13,
}

E_MEAN = 7.387210
E_STD = 2.456477
NU_MEAN = 0.398
NU_STD = 0.111


@dataclass(frozen=True)
class ImageTransformConfig:
    resize_height: int = 256
    resize_width: int | None = 256
    square_crop: bool = True
    patch_size: int = 16

    def validate(self) -> None:
        if self.resize_height <= 0:
            raise ValueError("resize_height must be positive")
        if self.resize_width is not None and self.resize_width <= 0:
            raise ValueError("resize_width must be positive")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")


def physics_targets(
    material: str | None,
    youngs_modulus: float | None,
    poisson_ratio: float | None,
) -> tuple[int, float, float, dict[str, Any], bool]:
    """Return PhysGM-compatible placeholders plus loss-validity metadata."""

    valid = (
        material in MATERIAL_TO_CLASS
        and youngs_modulus is not None
        and poisson_ratio is not None
        and np.isfinite(youngs_modulus)
        and np.isfinite(poisson_ratio)
        and youngs_modulus > 0
    )
    if not valid:
        return (
            0,
            0.0,
            0.0,
            {
                "material": material,
                "material_class": None,
                "E_raw": youngs_modulus,
                "E_norm": None,
                "nu_raw": poisson_ratio,
                "nu_norm": None,
            },
            False,
        )

    material_class = MATERIAL_TO_CLASS[material]
    e_norm = (np.log10(max(float(youngs_modulus), 1.0)) - E_MEAN) / E_STD
    nu_norm = (float(poisson_ratio) - NU_MEAN) / NU_STD
    return (
        material_class,
        float(e_norm),
        float(nu_norm),
        {
            "material": material,
            "material_class": material_class,
            "E_raw": float(youngs_modulus),
            "E_norm": float(e_norm),
            "nu_raw": float(poisson_ratio),
            "nu_norm": float(nu_norm),
        },
        True,
    )


def _rounded_size(value: int, patch_size: int) -> int:
    return max(patch_size, int(round(value / patch_size)) * patch_size)


def prepare_views(
    image_paths: Sequence[str | Path],
    intrinsics: Sequence[np.ndarray],
    config: ImageTransformConfig,
    *,
    depth_paths: Sequence[str | Path] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Load views as RGBA and apply one deterministic resize/crop contract."""

    config.validate()
    if len(image_paths) != len(intrinsics):
        raise ValueError("image_paths and intrinsics must have equal length")
    if depth_paths is not None and len(depth_paths) != len(image_paths):
        raise ValueError("depth_paths and image_paths must have equal length")
    if not image_paths:
        raise ValueError("At least one camera view is required")

    output_images: list[torch.Tensor] = []
    output_intrinsics: list[torch.Tensor] = []
    output_depths: list[torch.Tensor] = []

    for index, (image_path, intrinsic) in enumerate(zip(image_paths, intrinsics)):
        image = Image.open(image_path).convert("RGBA")
        original_width, original_height = image.size
        resize_height = config.resize_height
        resize_width = config.resize_width
        if resize_width is None:
            resize_width = int(
                round(resize_height * original_width / original_height)
            )
        resize_height = _rounded_size(resize_height, config.patch_size)
        resize_width = _rounded_size(resize_width, config.patch_size)
        image = image.resize((resize_width, resize_height), Image.Resampling.BILINEAR)

        K = np.asarray(intrinsic, dtype=np.float64)
        if K.shape == (4,):
            fx, fy, cx, cy = K.tolist()
        elif K.shape == (3, 3):
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        else:
            raise ValueError(f"Unsupported intrinsic shape: {K.shape}")
        fx *= resize_width / original_width
        fy *= resize_height / original_height
        cx *= resize_width / original_width
        cy *= resize_height / original_height

        crop_top = 0
        crop_left = 0
        output_height = resize_height
        output_width = resize_width
        if config.square_crop:
            side = min(resize_height, resize_width)
            crop_top = (resize_height - side) // 2
            crop_left = (resize_width - side) // 2
            image = image.crop(
                (crop_left, crop_top, crop_left + side, crop_top + side)
            )
            cx -= crop_left
            cy -= crop_top
            output_height = output_width = side

        image_array = np.asarray(image, dtype=np.float32).copy() / 255.0
        output_images.append(torch.from_numpy(image_array).permute(2, 0, 1))
        output_intrinsics.append(
            torch.tensor([fx, fy, cx, cy], dtype=torch.float32)
        )

        if depth_paths is not None:
            depth = np.load(depth_paths[index], allow_pickle=False)
            if depth.shape != (original_height, original_width):
                raise ValueError(
                    f"Depth/image shape mismatch for {depth_paths[index]}: "
                    f"{depth.shape} vs {(original_height, original_width)}"
                )
            depth_tensor = torch.from_numpy(depth.astype(np.float32))[None, None]
            depth_tensor = F.interpolate(
                depth_tensor,
                size=(resize_height, resize_width),
                mode="nearest",
            )[0]
            depth_tensor = depth_tensor[
                :,
                crop_top : crop_top + output_height,
                crop_left : crop_left + output_width,
            ]
            output_depths.append(depth_tensor)

    images = torch.stack(output_images)
    intrinsics_tensor = torch.stack(output_intrinsics)
    depths = torch.stack(output_depths) if depth_paths is not None else None
    return images, intrinsics_tensor, depths


def prepare_image_arrays(
    images: Sequence[np.ndarray],
    intrinsics: Sequence[np.ndarray],
    config: ImageTransformConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-memory equivalent of :func:`prepare_views` for video loaders."""

    config.validate()
    if len(images) != len(intrinsics) or not images:
        raise ValueError("images and intrinsics must have equal non-zero length")
    output_images: list[torch.Tensor] = []
    output_intrinsics: list[torch.Tensor] = []
    for image_array, intrinsic in zip(images, intrinsics):
        array = np.asarray(image_array)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError(f"Expected RGB/RGBA array, got {array.shape}")
        image = Image.fromarray(array.astype(np.uint8)).convert("RGBA")
        original_width, original_height = image.size
        resize_height = config.resize_height
        resize_width = config.resize_width
        if resize_width is None:
            resize_width = int(
                round(resize_height * original_width / original_height)
            )
        resize_height = _rounded_size(resize_height, config.patch_size)
        resize_width = _rounded_size(resize_width, config.patch_size)
        image = image.resize((resize_width, resize_height), Image.Resampling.BILINEAR)

        K = np.asarray(intrinsic, dtype=np.float64)
        if K.shape == (4,):
            fx, fy, cx, cy = K.tolist()
        elif K.shape == (3, 3):
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        else:
            raise ValueError(f"Unsupported intrinsic shape: {K.shape}")
        fx *= resize_width / original_width
        fy *= resize_height / original_height
        cx *= resize_width / original_width
        cy *= resize_height / original_height

        if config.square_crop:
            side = min(resize_height, resize_width)
            crop_top = (resize_height - side) // 2
            crop_left = (resize_width - side) // 2
            image = image.crop(
                (crop_left, crop_top, crop_left + side, crop_top + side)
            )
            cx -= crop_left
            cy -= crop_top

        output_images.append(
            torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1)
            / 255.0
        )
        output_intrinsics.append(
            torch.tensor([fx, fy, cx, cy], dtype=torch.float32)
        )
    return torch.stack(output_images), torch.stack(output_intrinsics)


def prepare_mask_arrays(
    masks: Sequence[np.ndarray], config: ImageTransformConfig
) -> torch.Tensor:
    """Apply the image resize/crop contract to binary masks."""

    config.validate()
    output = []
    for mask_array in masks:
        array = np.asarray(mask_array)
        if array.ndim != 2:
            raise ValueError(f"Expected 2D mask, got {array.shape}")
        original_height, original_width = array.shape
        resize_height = _rounded_size(config.resize_height, config.patch_size)
        resize_width = config.resize_width
        if resize_width is None:
            resize_width = int(
                round(resize_height * original_width / original_height)
            )
        resize_width = _rounded_size(resize_width, config.patch_size)
        mask = Image.fromarray((array > 0).astype(np.uint8) * 255)
        mask = mask.resize((resize_width, resize_height), Image.Resampling.NEAREST)
        if config.square_crop:
            side = min(resize_height, resize_width)
            crop_top = (resize_height - side) // 2
            crop_left = (resize_width - side) // 2
            mask = mask.crop(
                (crop_left, crop_top, crop_left + side, crop_top + side)
            )
        tensor = torch.from_numpy(
            (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        ).unsqueeze(0)
        output.append(tensor)
    return torch.stack(output)


def canonicalize_cameras(
    input_c2ws_metric: torch.Tensor,
    target_c2ws_metric: torch.Tensor,
    *,
    scale_multiplier: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Reproduce PhysGM camera normalization while retaining metric transforms."""

    input_c2ws_metric = torch.as_tensor(input_c2ws_metric, dtype=torch.float32)
    target_c2ws_metric = torch.as_tensor(target_c2ws_metric, dtype=torch.float32)
    if input_c2ws_metric.ndim != 3 or input_c2ws_metric.shape[1:] != (4, 4):
        raise ValueError("input_c2ws_metric must have shape (V,4,4)")
    if target_c2ws_metric.ndim != 3 or target_c2ws_metric.shape[1:] != (4, 4):
        raise ValueError("target_c2ws_metric must have shape (V,4,4)")

    position_avg = input_c2ws_metric[:, :3, 3].mean(0)
    forward_avg = F.normalize(input_c2ws_metric[:, :3, 2].mean(0), dim=0)
    down_raw = input_c2ws_metric[:, :3, 1].mean(0)
    down_orthogonal = down_raw - down_raw.dot(forward_avg) * forward_avg
    if down_orthogonal.norm() < 1e-8:
        raise ValueError("Input cameras do not define a stable canonical down axis")
    down_avg = F.normalize(down_orthogonal, dim=0)
    right_avg = torch.linalg.cross(down_avg, forward_avg)
    canonical_to_world = torch.eye(4, dtype=torch.float32)
    canonical_to_world[:3, :4] = torch.stack(
        [right_avg, down_avg, forward_avg, position_avg], dim=1
    )
    pos_avg_inv = torch.linalg.inv(canonical_to_world)

    target_centered = pos_avg_inv.unsqueeze(0) @ target_c2ws_metric
    position_max = target_centered[:, :3, 3].abs().max()
    if not torch.isfinite(position_max) or position_max <= 1e-8:
        raise ValueError("Target cameras have zero or invalid translation extent")
    scene_scale = torch.tensor(float(scale_multiplier), dtype=torch.float32) / position_max

    scale_transform = torch.eye(4, dtype=torch.float32)
    scale_transform[0, 0] = scene_scale
    scale_transform[1, 1] = scene_scale
    scale_transform[2, 2] = scene_scale
    world_to_model = scale_transform @ pos_avg_inv
    model_to_world = torch.linalg.inv(world_to_model)
    input_model = transform_camera_poses(input_c2ws_metric, world_to_model)
    target_model = transform_camera_poses(target_c2ws_metric, world_to_model)

    return {
        "input_c2ws": input_model,
        "test_c2ws": target_model,
        "pos_avg_inv": pos_avg_inv,
        "scene_scale": scene_scale,
        "metric": {
            "input_c2ws": input_c2ws_metric,
            "test_c2ws": target_c2ws_metric,
            "world_to_model": world_to_model,
            "model_to_world": model_to_world,
        },
    }


def transform_camera_poses(poses: torch.Tensor, world_to_model: torch.Tensor) -> torch.Tensor:
    """Apply the scene similarity to camera origins and rotate unit camera axes."""
    model_poses = world_to_model @ poses
    scale = torch.linalg.vector_norm(world_to_model[:3, 0])
    model_poses[..., :3, :3] = model_poses[..., :3, :3] / scale
    return model_poses


def transform_points(points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Apply one affine transform, or one transform per batch, to xyz tensors."""

    points = torch.as_tensor(points)
    transform = torch.as_tensor(transform, dtype=points.dtype, device=points.device)
    if points.shape[-1] != 3:
        raise ValueError("points must end with xyz=3")
    ones = torch.ones_like(points[..., :1])
    homogeneous = torch.cat([points, ones], dim=-1)
    if transform.shape == (4, 4):
        output = homogeneous @ transform.transpose(0, 1)
    elif transform.ndim == 3 and transform.shape[1:] == (4, 4):
        if points.ndim < 2 or points.shape[0] != transform.shape[0]:
            raise ValueError("Batched transforms must match the first point dimension")
        output = torch.einsum("bij,b...j->b...i", transform, homogeneous)
    else:
        raise ValueError("transform must have shape (4,4) or (B,4,4)")
    return output[..., :3]


def select_views(
    total_views: int,
    num_input_views: int,
    num_target_views: int,
    *,
    target_has_input: bool,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    if num_input_views <= 0 or num_target_views <= 0:
        raise ValueError("Input and target view counts must be positive")
    if total_views < num_input_views:
        raise ValueError("Not enough views for the requested PhysGM input")
    all_indices = np.arange(total_views)
    input_indices = rng.choice(all_indices, num_input_views, replace=False).tolist()
    if target_has_input:
        if num_target_views < num_input_views:
            raise ValueError("target views cannot be fewer than included input views")
        remaining = [index for index in all_indices if index not in input_indices]
        additional_count = num_target_views - num_input_views
        if additional_count > len(remaining):
            raise ValueError("Not enough remaining views for target_has_input")
        additional = (
            rng.choice(remaining, additional_count, replace=False).tolist()
            if additional_count
            else []
        )
        target_indices = input_indices + additional
    else:
        if total_views < num_target_views:
            raise ValueError("Not enough views for the requested target")
        target_indices = rng.choice(
            all_indices, num_target_views, replace=False
        ).tolist()
    return input_indices, target_indices


def trusted_pickle_load(path: str | Path, *, trusted: bool) -> Any:
    if not trusted:
        raise ValueError(
            f"Refusing to load pickle without trusted_pickle=True: {path}"
        )
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def empty_rollout() -> dict[str, None]:
    return {
        "object_points_m": None,
        "object_colors": None,
        "point_visibility": None,
        "motion_valid": None,
        "controller_points_m": None,
        "surface_points_m": None,
        "interior_points_m": None,
        "timestamps_s": None,
    }


def load_rollout(
    path: str | Path | None,
    *,
    trusted_pickle: bool,
    fps: float,
    max_frames: int | None = None,
) -> tuple[dict[str, Any], bool]:
    if path is None or not Path(path).is_file():
        return empty_rollout(), False
    rollout_path = Path(path)
    if rollout_path.suffix.lower() == ".npz":
        with np.load(rollout_path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
    elif rollout_path.suffix.lower() in {".pkl", ".pickle"}:
        data = trusted_pickle_load(rollout_path, trusted=trusted_pickle)
    else:
        raise ValueError(
            f"Unsupported rollout format {rollout_path.suffix!r}: {rollout_path}"
        )
    required = (
        "object_points",
        "object_colors",
        "object_visibilities",
        "object_motions_valid",
        "controller_points",
        "surface_points",
        "interior_points",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Rollout file {path} is missing: {missing}")

    object_points = np.asarray(data["object_points"], dtype=np.float32)
    time_steps = object_points.shape[0]
    if max_frames is not None:
        time_steps = min(time_steps, max_frames)
    object_points = object_points[:time_steps]
    visibility = np.asarray(data["object_visibilities"], dtype=bool)[:time_steps]
    motion_valid = np.asarray(data["object_motions_valid"], dtype=bool)
    if time_steps == 1 and motion_valid.shape[0] == 0:
        motion_valid = np.ones(visibility.shape, dtype=bool)
    elif motion_valid.shape[0] == time_steps - 1:
        motion_valid = np.concatenate([motion_valid, motion_valid[-1:]], axis=0)
    motion_valid = motion_valid[:time_steps]
    controller_points = np.asarray(data["controller_points"], dtype=np.float32)[
        :time_steps
    ]
    colors = np.asarray(data["object_colors"], dtype=np.float32)[:time_steps]
    timestamps = np.arange(time_steps, dtype=np.float32) / float(fps)

    rollout = {
        "object_points_m": torch.from_numpy(object_points),
        "object_colors": torch.from_numpy(colors),
        "point_visibility": torch.from_numpy(visibility),
        "motion_valid": torch.from_numpy(motion_valid),
        "controller_points_m": torch.from_numpy(controller_points),
        "surface_points_m": torch.from_numpy(
            np.asarray(data["surface_points"], dtype=np.float32)
        ),
        "interior_points_m": torch.from_numpy(
            np.asarray(data["interior_points"], dtype=np.float32)
        ),
        "timestamps_s": torch.from_numpy(timestamps),
    }
    return rollout, True


def load_rollout_pickle(
    path: str | Path | None,
    *,
    trusted_pickle: bool,
    fps: float,
    max_frames: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Backward-compatible wrapper for older adapter callers."""

    return load_rollout(
        path,
        trusted_pickle=trusted_pickle,
        fps=fps,
        max_frames=max_frames,
    )


def make_sample(
    *,
    dataset_name: str,
    sample_id: str,
    sequence_id: str,
    input_images: torch.Tensor,
    input_intr: torch.Tensor,
    input_c2ws_metric: torch.Tensor,
    test_images: torch.Tensor,
    test_intr: torch.Tensor,
    test_c2ws_metric: torch.Tensor,
    input_frame_idx: Iterable[int],
    test_frame_idx: Iterable[int],
    physical_class: int,
    e_norm: float,
    nu_norm: float,
    physics: Mapping[str, Any],
    has_physics_label: bool,
    rollout: Mapping[str, Any] | None = None,
    has_trajectory: bool = False,
    input_depth_m: torch.Tensor | None = None,
    test_depth_m: torch.Tensor | None = None,
    tactile: Any = None,
    camera_names: Sequence[str] = (),
    input_camera_idx: Sequence[int] | None = None,
    test_camera_idx: Sequence[int] | None = None,
    scale_multiplier: float = 1.0,
) -> dict[str, Any]:
    cameras = canonicalize_cameras(
        input_c2ws_metric,
        test_c2ws_metric,
        scale_multiplier=scale_multiplier,
    )
    input_camera_idx = (
        list(range(input_images.shape[0]))
        if input_camera_idx is None
        else list(input_camera_idx)
    )
    test_camera_idx = (
        list(range(test_images.shape[0]))
        if test_camera_idx is None
        else list(test_camera_idx)
    )
    if len(input_camera_idx) != input_images.shape[0]:
        raise ValueError("input_camera_idx must match the number of input views")
    if len(test_camera_idx) != test_images.shape[0]:
        raise ValueError("test_camera_idx must match the number of target views")
    all_camera_names = list(camera_names)
    if all_camera_names:
        input_camera_names = [all_camera_names[index] for index in input_camera_idx]
        test_camera_names = [all_camera_names[index] for index in test_camera_idx]
    else:
        input_camera_names = [str(index) for index in input_camera_idx]
        test_camera_names = [str(index) for index in test_camera_idx]

    return {
        "dataset_name": dataset_name,
        "sample_id": sample_id,
        "sequence_id": sequence_id,
        "camera_names": all_camera_names,
        "input_camera_names": input_camera_names,
        "test_camera_names": test_camera_names,
        "input_images": input_images,
        "input_intr": input_intr,
        "input_c2ws": cameras["input_c2ws"],
        "test_images": test_images,
        "test_intr": test_intr,
        "test_c2ws": cameras["test_c2ws"],
        "pos_avg_inv": cameras["pos_avg_inv"],
        "scene_scale": cameras["scene_scale"],
        "input_frame_idx": torch.tensor(list(input_frame_idx), dtype=torch.long),
        "test_frame_idx": torch.tensor(list(test_frame_idx), dtype=torch.long),
        "input_camera_idx": torch.tensor(input_camera_idx, dtype=torch.long),
        "test_camera_idx": torch.tensor(test_camera_idx, dtype=torch.long),
        "physical_class": torch.tensor(physical_class, dtype=torch.long),
        "E": torch.tensor(e_norm, dtype=torch.float32),
        "nu": torch.tensor(nu_norm, dtype=torch.float32),
        "physics": dict(physics),
        "metric": cameras["metric"],
        "rollout": dict(rollout) if rollout is not None else empty_rollout(),
        "aux": {
            "input_depth_m": input_depth_m,
            "test_depth_m": test_depth_m,
            "tactile": tactile,
        },
        "supervision": {
            "has_rendering": True,
            "has_physics_label": has_physics_label,
            "has_trajectory": has_trajectory,
            "has_depth": input_depth_m is not None or test_depth_m is not None,
            "has_tactile": tactile is not None,
        },
    }

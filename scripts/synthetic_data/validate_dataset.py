#!/usr/bin/env python3
"""Validate a generated dynamic RGB-D sequence and its physical motion."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
from PIL import Image


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def validate(root: Path) -> dict:
    metadata = load_json(root / "metadata.json")
    frame_count = metadata.get("frame_num")
    camera_count = metadata.get("camera_count")
    width, height = metadata.get("WH", (None, None))
    if not all(isinstance(value, int) and value > 0 for value in (frame_count, camera_count, width, height)):
        raise ValueError("metadata must contain positive frame_num, camera_count, and WH")
    if camera_count != 3:
        raise ValueError(f"expected three cameras, got {camera_count}")

    intrinsics = np.asarray(metadata.get("intrinsics"), dtype=np.float64)
    if intrinsics.shape != (camera_count, 3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError(f"invalid intrinsics shape or values: {intrinsics.shape}")
    serial_numbers = metadata.get("serial_numbers")
    if not isinstance(serial_numbers, list) or len(serial_numbers) != camera_count:
        raise ValueError("metadata serial_numbers must contain one entry per camera")
    if metadata.get("camera_convention", {}).get("coordinates") != "opencv":
        raise ValueError("camera_convention.coordinates must be 'opencv'")
    if metadata.get("apply_empm_camera_1_offset") is not False:
        raise ValueError("synthetic data must disable EMPM's legacy camera-1 offset")

    # This pickle is generated locally by this pipeline. Do not apply this
    # validation routine to untrusted archives without isolating the process.
    with (root / "calibrate.pkl").open("rb") as stream:
        c2ws = pickle.load(stream)
    c2ws = np.asarray(c2ws, dtype=np.float64)
    if c2ws.shape != (camera_count, 4, 4) or not np.isfinite(c2ws).all():
        raise ValueError(f"invalid camera extrinsics: {c2ws.shape}")
    if not np.allclose(c2ws[:, 3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
        raise ValueError("camera matrices have invalid homogeneous bottom rows")

    depth_values = []
    reconstructed_controller_points = [[] for _ in range(frame_count)]
    object_pixels = 0
    controller_pixels = 0
    for camera_index in range(camera_count):
        mask_info = load_json(root / "mask" / f"mask_info_{camera_index}.json")
        if mask_info != {"0": "cloth", "1": "hand"}:
            raise ValueError(f"unexpected mask labels for camera {camera_index}: {mask_info}")
        for frame_index in range(frame_count):
            color_path = root / "color" / str(camera_index) / f"{frame_index}.png"
            depth_path = root / "depth" / str(camera_index) / f"{frame_index}.npy"
            object_path = root / "mask" / str(camera_index) / "0" / f"{frame_index}.png"
            controller_path = root / "mask" / str(camera_index) / "1" / f"{frame_index}.png"
            for path in (color_path, depth_path, object_path, controller_path):
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"missing or empty output: {path}")

            with Image.open(color_path) as image:
                if image.size != (width, height):
                    raise ValueError(f"wrong RGB size in {color_path}: {image.size}")
            depth = np.load(depth_path, allow_pickle=False)
            if depth.shape != (height, width) or depth.dtype != np.uint16:
                raise ValueError(
                    f"wrong depth format in {depth_path}: {depth.shape}, {depth.dtype}"
                )
            object_mask = np.asarray(Image.open(object_path).convert("L")) > 0
            controller_mask = np.asarray(Image.open(controller_path).convert("L")) > 0
            object_pixels += int(object_mask.sum())
            controller_pixels += int(controller_mask.sum())
            visible = object_mask | controller_mask
            if visible.any():
                valid_ratio = float((depth[visible] > 0).mean())
                # Hard label edges are antialiased independently from the depth
                # pass, so a narrow sub-pixel fringe can legitimately lack depth.
                if valid_ratio < 0.90:
                    raise ValueError(
                        f"depth/mask mismatch in camera {camera_index}, frame {frame_index}: "
                        f"valid ratio {valid_ratio:.3f}"
                    )
                visible_depth = depth[visible]
                depth_values.append(visible_depth[visible_depth > 0])
            controller_valid = controller_mask & (depth > 0)
            if controller_valid.any():
                pixel_y, pixel_x = np.nonzero(controller_valid)
                z = depth[controller_valid].astype(np.float64) / 1000.0
                intrinsic = intrinsics[camera_index]
                camera_points = np.column_stack(
                    (
                        (pixel_x - intrinsic[0, 2]) * z / intrinsic[0, 0],
                        (pixel_y - intrinsic[1, 2]) * z / intrinsic[1, 1],
                        z,
                        np.ones_like(z),
                    )
                )
                world_points = (c2ws[camera_index] @ camera_points.T).T[:, :3]
                reconstructed_controller_points[frame_index].append(world_points)

    if object_pixels == 0 or controller_pixels == 0 or not depth_values:
        raise ValueError("rendered object/controller masks or depths are empty")

    actions = np.load(root / "actions.npz", allow_pickle=False)
    poses = actions["controller_poses"]
    positions = actions["controller_positions"]
    if poses.shape != (frame_count, 4, 4) or positions.shape != (frame_count, 3):
        raise ValueError("actions.npz has unexpected controller trajectory shapes")
    controller_motion = float(np.linalg.norm(positions - positions[0], axis=1).max())
    if controller_motion < 0.05:
        raise ValueError(f"controller barely moves: {controller_motion:.6f} m")
    controller_reconstruction_errors = []
    for frame_index, point_sets in enumerate(reconstructed_controller_points):
        if not point_sets:
            continue
        reconstructed_center = np.median(np.concatenate(point_sets), axis=0)
        controller_reconstruction_errors.append(
            float(np.linalg.norm(reconstructed_center - positions[frame_index]))
        )
    if not controller_reconstruction_errors:
        raise ValueError("could not reconstruct controller points from RGB-D")
    maximum_controller_reconstruction_error = max(controller_reconstruction_errors)
    if maximum_controller_reconstruction_error > 0.15:
        raise ValueError(
            "camera convention is inconsistent with RGB-D unprojection: "
            f"controller error {maximum_controller_reconstruction_error:.6f} m"
        )

    first_vertices = np.load(
        root / "ground_truth" / "vertices" / "0.npz", allow_pickle=False
    )["vertices"]
    maximum_vertex_displacement = 0.0
    for frame_index in range(1, frame_count):
        vertices = np.load(
            root / "ground_truth" / "vertices" / f"{frame_index}.npz",
            allow_pickle=False,
        )["vertices"]
        if vertices.shape != first_vertices.shape:
            raise ValueError("deformable mesh topology changed unexpectedly")
        displacement = np.linalg.norm(vertices - first_vertices, axis=1).max()
        maximum_vertex_displacement = max(maximum_vertex_displacement, float(displacement))
    if maximum_vertex_displacement < 0.005:
        raise ValueError(
            f"deformable object did not visibly deform: {maximum_vertex_displacement:.6f} m"
        )

    concatenated_depth = np.concatenate(depth_values)
    loader_range_fraction = float(
        ((concatenated_depth > 200) & (concatenated_depth < 1500)).mean()
    )
    if loader_range_fraction < 0.95:
        raise ValueError(
            "fewer than 95% of visible depths pass the PhysTwin/EMPM 0.2-1.5 m "
            f"loader gate: {loader_range_fraction:.3f}"
        )
    report = {
        "valid": True,
        "dataset": str(root),
        "scenario": metadata.get("scenario"),
        "frames": frame_count,
        "cameras": camera_count,
        "resolution": [width, height],
        "controller_motion_m": controller_motion,
        "maximum_controller_reconstruction_error_m": (
            maximum_controller_reconstruction_error
        ),
        "maximum_vertex_displacement_m": maximum_vertex_displacement,
        "visible_depth_mm": {
            "minimum": int(concatenated_depth.min()),
            "median": float(np.median(concatenated_depth)),
            "maximum": int(concatenated_depth.max()),
        },
        "loader_depth_range_fraction": loader_range_fraction,
        "physics_ground_truth": metadata.get("physics", {}).get("solver"),
        "mpm_parameter_ground_truth": metadata.get("physics", {}).get(
            "ground_truth_is_mpm_compatible"
        ),
    }
    if not all(
        math.isfinite(value)
        for value in (controller_motion, maximum_vertex_displacement)
    ):
        raise ValueError("motion statistics contain non-finite values")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"dataset does not exist: {root}")
    report = validate(root)
    if args.write_report:
        (root / "validation_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

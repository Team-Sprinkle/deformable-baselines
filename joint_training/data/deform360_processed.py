"""Prepare hosted Deform360 processed archives for the unified loader."""

from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np


def quaternion_to_rotation(qvec: Sequence[float]) -> np.ndarray:
    """Convert a COLMAP ``(qw, qx, qy, qz)`` quaternion to a rotation."""

    quaternion = np.asarray(qvec, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("qvec must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("qvec has zero norm")
    qw, qx, qy, qz = quaternion / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def parse_metric_camera_file(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Read hosted COLMAP-style camera rows as metric ``K`` and ``c2w``."""

    cameras: dict[str, dict[str, np.ndarray]] = {}
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 19:
            raise ValueError(
                f"Expected 19 camera fields at {path}:{line_number}, got {len(fields)}"
            )
        camera_name = fields[11]
        if camera_name in cameras:
            raise ValueError(f"Duplicate camera {camera_name!r} in {path}")
        fx, fy, cx, cy = map(float, fields[3:7])
        qvec = np.asarray(list(map(float, fields[12:16])), dtype=np.float64)
        tvec = np.asarray(list(map(float, fields[16:20])), dtype=np.float64)
        world_to_camera = np.eye(4, dtype=np.float64)
        world_to_camera[:3, :3] = quaternion_to_rotation(qvec)
        world_to_camera[:3, 3] = tvec
        cameras[camera_name] = {
            "intrinsics": np.array(
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            ),
            "c2w": np.linalg.inv(world_to_camera),
        }
    if not cameras:
        raise ValueError(f"No cameras found in {path}")
    return cameras


def _safe_member_name(member: tarfile.TarInfo) -> PurePosixPath:
    name = PurePosixPath(member.name)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"Unsafe tar member: {member.name}")
    return name


def _extract_camera_inputs(
    archive_path: Path,
    output_dir: Path,
    camera_names: Sequence[str],
) -> None:
    expected = {
        PurePosixPath(camera) / filename
        for camera in camera_names
        for filename in ("undistorted.mp4", "aligned_timestamps.txt")
    }
    found: set[PurePosixPath] = set()
    with tarfile.open(archive_path, "r") as archive:
        for member in archive:
            name = _safe_member_name(member)
            if name not in expected:
                continue
            if not member.isfile():
                raise ValueError(f"Expected a regular file in {archive_path}: {name}")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Cannot read {name} from {archive_path}")
            destination = output_dir.joinpath(*name.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source, destination.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
            found.add(name)
    missing = sorted(str(name) for name in expected - found)
    if missing:
        raise FileNotFoundError(
            f"Camera archive {archive_path} is missing {len(missing)} required files: "
            + ", ".join(missing[:8])
        )


def _extract_aligned_masks(
    archive_path: Path,
    output_dir: Path,
    camera_names: Sequence[str],
    start_frame: int,
    end_frame: int,
) -> None:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Preparing Deform360 masks requires h5py") from exc
    expected = {
        PurePosixPath(camera) / "mask_refined.h5" for camera in camera_names
    }
    found: set[PurePosixPath] = set()
    with tarfile.open(archive_path, "r") as archive:
        for member in archive:
            name = _safe_member_name(member)
            if name not in expected:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Cannot read {name} from {archive_path}")
            payload = io.BytesIO(source.read())
            destination = output_dir.joinpath(*name.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(payload, "r") as input_file:
                masks = np.asarray(input_file["data"][start_frame : end_frame + 1])
            with h5py.File(destination, "w") as output_file:
                output_file.create_dataset(
                    "data", data=masks, compression="gzip", compression_opts=1
                )
            found.add(name)
    missing = sorted(str(name) for name in expected - found)
    if missing:
        raise FileNotFoundError(
            f"Camera archive {archive_path} is missing refined masks: {missing[:8]}"
        )


def _read_point_cloud_window(
    archive_path: Path,
    start_frame: int,
    end_frame: int,
) -> tuple[np.ndarray, np.ndarray]:
    requested = {
        f"pcd_clean/{frame:06d}.npz": frame
        for frame in range(start_frame, end_frame + 1)
    }
    points: dict[int, np.ndarray] = {}
    colors: dict[int, np.ndarray] = {}
    with tarfile.open(archive_path, "r") as archive:
        for member in archive:
            name = str(_safe_member_name(member))
            if name not in requested:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Cannot read {name} from {archive_path}")
            with source, np.load(io.BytesIO(source.read()), allow_pickle=False) as data:
                frame = requested[name]
                points[frame] = np.asarray(data["pts"], dtype=np.float32)
                colors[frame] = np.asarray(data["colors"], dtype=np.float32)
    missing = sorted(set(requested.values()) - set(points))
    if missing:
        raise FileNotFoundError(
            f"Point-cloud archive {archive_path} is missing frames: {missing[:8]}"
        )
    point_list = [points[frame] for frame in range(start_frame, end_frame + 1)]
    color_list = [colors[frame] for frame in range(start_frame, end_frame + 1)]
    shapes = {value.shape for value in point_list}
    if len(shapes) != 1:
        raise ValueError(
            f"Unified rollout requires a fixed point count; found shapes {sorted(shapes)}"
        )
    if any(point.shape != color.shape for point, color in zip(point_list, color_list)):
        raise ValueError("Point and color shapes differ in the selected frame window")
    return np.stack(point_list), np.stack(color_list)


def _atomic_save_camera_dict(path: Path, values: Mapping[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, dict(values), allow_pickle=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prepare_processed_episode(
    source_episode: str | Path,
    output_episode: str | Path,
    *,
    trusted_legacy_robot_pickle: bool,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert one hosted processed episode into an aligned unified input."""

    if not trusted_legacy_robot_pickle:
        raise ValueError(
            "The hosted robot.npy is pickle-backed; pass explicit trust only for "
            "the pinned brownu/deform360_processed release."
        )
    try:
        from deform360.processing.control_points_stage import _frame_controller_points
        from deform360.robot import RobotState, load_robot_state, save_robot_state
    except ImportError as exc:
        raise ImportError(
            "Install the Deform360 submodule with `pip install -e Deform360`."
        ) from exc

    source_episode = Path(source_episode).resolve()
    output_episode = Path(output_episode).resolve()
    if not source_episode.is_dir():
        raise NotADirectoryError(source_episode)
    required = (
        "metadata.json",
        "metric_params_refined_undistorted.txt",
        "cameras.tar",
        "pcd_clean.tar",
        "robot/robot.npy",
    )
    missing = [name for name in required if not (source_episode / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete processed episode {source_episode}: {missing}")
    if output_episode.exists() and not overwrite:
        marker = output_episode / ".prepared.json"
        if marker.is_file():
            return json.loads(marker.read_text(encoding="utf-8"))
        raise FileExistsError(output_episode)

    metadata = json.loads(
        (source_episode / "metadata.json").read_text(encoding="utf-8")
    )
    camera_names = [str(name) for name in metadata["cameras"]]
    start_frame = int(metadata["start_frame"])
    end_frame = int(metadata["end_frame"])
    frame_count = end_frame - start_frame + 1
    if frame_count != int(metadata["frame_num"]):
        raise ValueError(
            f"Frame-window mismatch in {source_episode}: {frame_count} != "
            f"{metadata['frame_num']}"
        )
    calibrations = parse_metric_camera_file(
        source_episode / "metric_params_refined_undistorted.txt"
    )
    missing_calibration = sorted(set(camera_names) - set(calibrations))
    if missing_calibration:
        raise KeyError(f"Missing camera calibration: {missing_calibration}")
    intrinsics = {
        camera: np.asarray(value, dtype=np.float64)
        for camera, value in zip(camera_names, metadata["intrinsics"])
    }
    for camera in camera_names:
        if not np.allclose(
            intrinsics[camera], calibrations[camera]["intrinsics"], atol=1e-8, rtol=0.0
        ):
            raise ValueError(f"Metadata/calibration intrinsics differ for {camera}")
    extrinsics = {camera: calibrations[camera]["c2w"] for camera in camera_names}

    object_points, object_colors = _read_point_cloud_window(
        source_episode / "pcd_clean.tar", start_frame, end_frame
    )
    robot = load_robot_state(
        source_episode / "robot" / "robot.npy",
        trusted_legacy_pickle=True,
    )
    if robot.num_frames <= end_frame:
        raise ValueError(
            f"Robot state has {robot.num_frames} frames but window ends at {end_frame}"
        )
    controller_points = np.stack(
        [_frame_controller_points(robot, frame) for frame in range(start_frame, end_frame + 1)]
    ).astype(np.float32)

    output_episode.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_episode.name}.", dir=output_episode.parent)
    )
    try:
        _extract_camera_inputs(
            source_episode / "cameras.tar", temporary, camera_names
        )
        _extract_aligned_masks(
            source_episode / "cameras.tar",
            temporary,
            camera_names,
            start_frame,
            end_frame,
        )
        _atomic_save_camera_dict(temporary / "undistorted_intrinsics.npy", intrinsics)
        _atomic_save_camera_dict(temporary / "extrinsics.npy", extrinsics)
        sliced_robot = RobotState(
            actions=robot.actions[start_frame : end_frame + 1],
            T_worlds=robot.T_worlds[start_frame : end_frame + 1],
            openings=robot.openings[start_frame : end_frame + 1],
            bimanual=robot.bimanual,
        )
        save_robot_state(temporary / "robot" / "robot.npz", sliced_robot)
        valid = np.ones(object_points.shape[:2], dtype=np.bool_)
        np.savez_compressed(
            temporary / "rollout.npz",
            object_points=object_points,
            object_colors=object_colors,
            object_visibilities=valid,
            object_motions_valid=valid,
            controller_points=controller_points,
            surface_points=np.zeros((0, 3), dtype=np.float32),
            interior_points=np.zeros((0, 3), dtype=np.float32),
        )
        shutil.copy2(source_episode / "metadata.json", temporary / "source_metadata.json")
        shutil.copy2(
            source_episode / "metric_params_refined_undistorted.txt",
            temporary / "metric_params_refined_undistorted.txt",
        )
        prepared_metadata = {
            "source_episode": str(source_episode),
            "source_start_frame": start_frame,
            "source_end_frame": end_frame,
            "frame_num": frame_count,
            "fps": float(metadata.get("fps", 30.0)),
            "cameras": camera_names,
            "object_point_count": int(object_points.shape[1]),
            "controller_point_count": int(controller_points.shape[1]),
            "rollout_filename": "rollout.npz",
        }
        (temporary / "metadata.json").write_text(
            json.dumps(prepared_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (temporary / ".prepared.json").write_text(
            json.dumps(prepared_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_episode.exists():
            shutil.rmtree(output_episode)
        os.replace(temporary, output_episode)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return prepared_metadata

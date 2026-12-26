"""Audit Deform360 prepared geometry against video and synchronized tactile data.

Run with the Deform360 checkout on PYTHONPATH and the data dependencies installed.
The audit reads source data and writes a report, leaving the dataset untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial import cKDTree

from deform360.layout import camera_recordings, list_camera_names, list_tactile_names, tactile_recordings
from deform360.processing.robot_stage import DEFAULT_MARKER_SIZES_M, EEF_OFFSET_M, marker_gripper_offset
from deform360.robot import build_aruco_detector, detect_aruco_observations, make_transform, observation_to_world
from deform360.tactile import align_tactile, load_tactile_baseline, load_tactile_frames, normalize_tactile
from deform360.timestamps import parse_timestamp_file, timestamp_to_microseconds
from joint_training.data.deform360_processed import parse_metric_camera_file


def raw_inventory(raw_root: Path) -> list[dict]:
    inventory = []
    for obj in sorted(raw_root.iterdir()):
        if not obj.is_dir():
            continue
        cameras = list_camera_names(obj)
        if not cameras:
            continue
        reference = cameras[0]
        sensors = list_tactile_names(obj)
        inventory.append({
            "object": obj.name,
            "cameras": len(cameras),
            "reference_camera": reference,
            "reference_camera_timestamp_pairs": len(camera_recordings(obj / reference, strict=False)),
            "tactile_sensors": len(sensors),
            "tactile_sensors_with_baseline_and_pairs": sum(
                any((obj / name).glob("median_*.npy")) and bool(tactile_recordings(obj / name, strict=False))
                for name in sensors
            ),
        })
    return inventory


def camera_samples(episode: Path, metadata: dict, frames: int):
    names = metadata["cameras"]
    timeline = parse_timestamp_file(episode / names[0] / "aligned_timestamps.txt")
    first = metadata["source_start_frame"]
    if len(timeline) != frames:
        timeline = timeline[first:first + frames]
    if len(timeline) != frames:
        raise ValueError(f"Camera timeline length differs from the point tracks in {episode}")
    return [(time, index) for index, (time, _) in enumerate(timeline)]


def sensor_agreement(raw_object: Path, timeline, gaps_mm: np.ndarray, tolerance_us: int) -> dict:
    if not raw_object.is_dir():
        return {"status": "raw object unavailable"}
    names = list_tactile_names(raw_object)
    if not names:
        return {"status": "no sensors"}
    reference = np.array([timestamp_to_microseconds(time) for time, _ in timeline], dtype=np.int64)
    frame_valid = np.ones(len(timeline), dtype=bool)
    pressure_by_gripper: dict[str, np.ndarray] = {}
    usable = {}
    missing = {}
    for name in names:
        directory = raw_object / name
        baselines = sorted(directory.glob("median_*.npy"))
        if not baselines:
            missing[name] = "no baseline"
            continue
        choices = []
        for capture in tactile_recordings(directory, strict=False):
            pairs = parse_timestamp_file(capture.timestamp_path)
            if pairs:
                min_time = min(timestamp_to_microseconds(t) for t, _ in pairs)
                max_time = max(timestamp_to_microseconds(t) for t, _ in pairs)
                overlap = np.count_nonzero((reference >= min_time) & (reference <= max_time))
                if overlap:
                    choices.append((overlap, capture, pairs))
        if not choices:
            missing[name] = "no exact tactile recording overlaps the camera timestamps"
            continue
        _, capture, pairs = max(choices, key=lambda item: item[0])
        start_time = min(timestamp_to_microseconds(t) for t, _ in pairs)
        earlier = [path for path in baselines if path.stem.removeprefix("median_").isdigit()
                   and int(path.stem.removeprefix("median_")) <= start_time]
        if not earlier:
            missing[name] = "no timestamped baseline preceding the tactile recording"
            continue
        baseline = max(earlier, key=lambda path: int(path.stem.removeprefix("median_")))
        try:
            normalized = normalize_tactile(load_tactile_frames(capture.data_path), load_tactile_baseline(baseline))
            aligned = align_tactile(normalized, pairs, timeline, tolerance_us=tolerance_us, out_of_tolerance="drop")
        except (ValueError, OSError) as exc:
            missing[name] = str(exc)
            continue
        accepted = np.zeros(len(timeline), dtype=bool)
        for match in aligned.matches:
            if match.accepted:
                accepted[match.output_index] = True
        frame_valid &= accepted
        group = name.rsplit("_", 1)[0]
        # The released URDF only uses the first 12 taxel rows.
        count = (aligned.data[:, :12] > 0).sum(axis=(1, 2))
        pressure_by_gripper[group] = pressure_by_gripper.get(group, np.zeros(len(timeline), dtype=np.int64)) + count
        usable[name] = {"file": capture.data_path.name, "baseline": baseline.name,
                        "aligned_frames": int(accepted.sum())}
    result = {"sensors": usable, "missing_sensors": missing}
    if missing or not frame_valid.any():
        return {**result, "status": "incomplete tactile labels"}
    # Union across grippers avoids assigning side semantics to a monomanual capture.
    contact = np.stack(tuple(pressure_by_gripper.values())).max(axis=0) > 1
    by_gripper = {}
    for group, pressure in pressure_by_gripper.items():
        active = (pressure > 1) & frame_valid
        indices = np.flatnonzero(active)
        by_gripper[group] = {
            "active_frames": int(active.sum()),
            "first_active_frame": int(indices[0]) if len(indices) else None,
            "active_frames_within_3mm": int((active & (gaps_mm <= 3)).sum()),
            "contact_frames_with_gap_over_10mm": int((active & (gaps_mm > 10)).sum()),
        }
    counts = {}
    for radius in (1, 2, 3, 5, 8, 10):
        predicted = gaps_mm <= radius
        counts[str(radius)] = {
            "tp": int((predicted & contact & frame_valid).sum()),
            "fp": int((predicted & ~contact & frame_valid).sum()),
            "fn": int((~predicted & contact & frame_valid).sum()),
            "tn": int((~predicted & ~contact & frame_valid).sum()),
        }
    return {**result, "status": "aligned", "valid_frames": int(frame_valid.sum()),
            "tactile_contact_frames": int((contact & frame_valid).sum()),
            "tactile_by_gripper": by_gripper, "by_radius_mm": counts}


def project_points(points, camera, shape):
    pose = camera["c2w"]
    camera_xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = camera_xyz @ camera["intrinsics"].T
    pixels = np.rint(projected[:, :2] / np.maximum(projected[:, 2:], 1e-6)).astype(np.int64)
    height, width = shape
    keep = ((camera_xyz[:, 2] > 0) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    return pixels, keep


def video_alignment(episode, metadata, points, poses):
    camera_names = metadata["cameras"][::2]
    calibrated = parse_metric_camera_file(episode / "metric_params_refined_undistorted.txt")
    detector = build_aruco_detector()
    wrist_offset = make_transform(np.eye(3), EEF_OFFSET_M)
    n = len(points)
    frames = sorted({0, n // 2, n - 1})
    hits = {frame: [] for frame in frames}
    wrist_error = {frame: [] for frame in frames}
    for name in camera_names:
        camera = calibrated[name]
        video = cv2.VideoCapture(str(episode / name / "undistorted.mp4"))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        shift = metadata["source_start_frame"] if count > metadata["source_end_frame"] else 0
        try:
            with h5py.File(episode / name / "mask_refined.h5", "r") as masks:
                for frame in frames:
                    silhouette = masks["data"][frame] > 0
                    pixels, keep = project_points(points[frame], camera, silhouette.shape)
                    if silhouette.any() and keep.any():
                        hits[frame].append(float(np.mean(silhouette[pixels[keep, 1], pixels[keep, 0]])))
                    video.set(cv2.CAP_PROP_POS_FRAMES, frame + shift)
                    ok, image = video.read()
                    if not ok:
                        continue
                    observations = detect_aruco_observations(
                        image, camera["intrinsics"], DEFAULT_MARKER_SIZES_M, detector=detector,
                    )
                    for obs in observations:
                        tag = obs.marker_id
                        gripper, part = divmod(tag, 8)
                        if part not in (2, 3, 4, 5) or gripper >= poses.shape[1]:
                            continue
                        observed = observation_to_world(
                            obs, camera["c2w"], marker_from_target=marker_gripper_offset(tag),
                        ) @ wrist_offset
                        distance = np.linalg.norm(observed[:3, 3] - poses[frame, gripper, :3, 3])
                        wrist_error[frame].append(float(distance * 1000))
        finally:
            video.release()
    return [{
        "frame": frame, "camera_mask_views": len(hits[frame]),
        "object_mask_overlap_median": float(np.median(hits[frame])) if hits[frame] else None,
        "aruco_wrist_observations": len(wrist_error[frame]),
        "aruco_wrist_error_median_mm": float(np.median(wrist_error[frame])) if wrist_error[frame] else None,
    } for frame in frames]


def audit_episode(episode: Path, raw: Path, case: str, tolerance_us: int) -> dict:
    metadata = json.loads((episode / "metadata.json").read_text())
    with np.load(episode / "rollout.npz", allow_pickle=False) as data:
        points = data["object_points"]
        taxels = data["controller_points"]
    with np.load(episode / "robot/robot.npz", allow_pickle=False) as robot:
        poses = robot["T_worlds"].reshape(len(points), -1, 4, 4)
        opening = robot["openings"]
    initial_min_y = float(points[0, :, 1].min() * 1000)
    gaps = np.array([cKDTree(obj).query(hand)[0].min() for obj, hand in zip(points, taxels, strict=True)]) * 1000
    object_name = case.split("/", 1)[0]
    timeline = camera_samples(episode, metadata, len(points))
    return {
        "episode": case, "frames": len(points), "source": str(episode),
        "grippers": poses.shape[1], "opening_range_mm": [float(opening.min() * 1000), float(opening.max() * 1000)],
        "frames_below_40mm_opening": int((opening.reshape(len(points), -1) < .04).any(1).sum()),
        "minimum_gt_pad_gap_mm": float(gaps.min()),
        "frames_within_3mm": int((gaps <= 3).sum()),
        "initial_minimum_object_y_mm": initial_min_y,
        "video_alignment": video_alignment(episode, metadata, points, poses),
        "tactile_agreement": sensor_agreement(raw / object_name, timeline, gaps, tolerance_us),
    }


def run(args):
    cv2.setNumThreads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"raw_inventory": raw_inventory(args.raw), "prepared": [], "tactile_sync_tolerance_us": args.tolerance_us}
    for rollout in sorted(args.prepared.glob("*/episode_*/rollout.npz")):
        case = rollout.parent.relative_to(args.prepared).as_posix()
        source = rollout.parent
        if args.repaired and (args.repaired / case / "rollout.npz").is_file():
            source = args.repaired / case
        row = audit_episode(source, args.raw, case, args.tolerance_us)
        report["prepared"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(case, row["frames"], "frames", row["tactile_agreement"]["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Prepared processed/ root")
    parser.add_argument("--repaired", type=Path, help="Validated per-episode pose overrides")
    parser.add_argument("--raw", type=Path, required=True, help="Raw object directory root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance-us", type=int, default=20_000)
    run(parser.parse_args())

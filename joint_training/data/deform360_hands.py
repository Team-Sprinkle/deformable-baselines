"""Where the Deform360 grippers really are, and when they feel the object.

The released pose and opening of the grippers are off by about 1 cm, differently in every clip and frame, although
the square markers on the fingers are sharp in many cameras. Here the pads are placed by those markers alone. An
episode is measured when it is first used, which takes a minute or two for its 30 or more videos, and the result is
kept beside the released files:

  robot/finger_markers.npz   corners (T, 14, 4, 3) in metres of every marker, NaN where fewer than three cameras see it
  robot/touch.npz            pressed (T, H, 2), the number of cells that feel something on each pad

Touch is a label for training and tests. New motions and other datasets have none.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
import warnings

import numpy as np
import torch

from .deform360_tactile import read_pressed_cells

# One gripper model, measured in the photos of nine clips: the middle of the pads as seen from the middle of the two
# finger markers, along the fingers and across them, and the distance of the markers when nothing is between the pads.
PAD_ALONG_M, PAD_ACROSS_M, MARKERS_CLOSED_M = 0.067, -0.019, 0.0385
FINGER_MARKERS = ((0, 1), (8, 9))  # on the two fingers of either gripper
MARKERS, AGREE_PX = 14, 4.0


def _watch(job):
    """Corners of the markers in every frame of one camera."""
    import cv2

    video, first, count = job
    capture, seen = cv2.VideoCapture(str(video)), []
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    for index in range(first + count):
        if not capture.grab():
            break
        if index < first:
            continue
        gray = cv2.cvtColor(capture.retrieve()[1], cv2.COLOR_BGR2GRAY)
        corners, names, _ = detector.detectMarkers(cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        seen.append({} if names is None else {int(m): c[0] / 2 - 0.25 for m, c in zip(names.ravel(), corners) if m < MARKERS})
    capture.release()
    return seen + [{}] * (count - len(seen))


def _meet(cameras, pixels):
    """The place (3,) that projects to ``pixels`` (N, 2) in ``cameras`` (N, 3, 4), by least squares."""
    rows = np.concatenate([np.stack((u * camera[2] - camera[0], v * camera[2] - camera[1])) for camera, (u, v) in zip(cameras, pixels)])
    place = np.linalg.svd(rows)[2][-1]
    return place[:3] / place[3]


def _off(cameras, pixels, place):
    seen = cameras @ np.append(place, 1)
    return np.linalg.norm(seen[:, :2] / seen[:, 2:] - pixels, axis=1)


def _triangulate(cameras, corners):
    """Corners (4, 3) of a marker from those (N, 4, 2) seen in N cameras; None where three do not agree."""
    middle, best = corners.mean(1), None
    for a, b in combinations(range(len(cameras)), 2):
        good = _off(cameras, middle, _meet(cameras[[a, b]], middle[[a, b]])) < AGREE_PX
        if best is None or good.sum() > best.sum():
            best = good
    if best is None or best.sum() < 3:
        return None
    return np.stack([_meet(cameras[best], corners[best, k]) for k in range(4)])


def _places(episode: Path, videos: Sequence[str | Path]) -> list[Path]:
    """The episode, and the same OBJECT/episode_N below other roots."""
    return [episode, *(Path(root) / episode.parent.name / episode.name for root in videos)]


def _start(episode: Path) -> int:
    return json.loads((episode / "metadata.json").read_text())["source_start_frame"]


def _kept(path: Path, make) -> dict[str, np.ndarray]:
    """The arrays in ``path``, which ``make`` gives when there is no such file yet. Several workers may do so at once."""
    if not path.exists():
        mine = path.with_name(f".{path.stem}.{os.getpid()}.npz")
        np.savez_compressed(mine, **make())
        mine.replace(path)
    with np.load(path) as data:
        return dict(data)


def finger_markers(episode: str | Path, frames: int, videos: Sequence[str | Path] = ()) -> np.ndarray:
    """Corners (T, 14, 4, 3) of all markers. ``videos`` are more roots to look for the cameras of the episode in."""
    episode = Path(episode)

    def make():
        from .deform360_processed import parse_metric_camera_file

        start, cameras = _start(episode), {}
        for place in _places(episode, videos):
            calibration = place / "metric_params_refined_undistorted.txt"
            for camera, value in parse_metric_camera_file(calibration).items() if calibration.exists() else ():
                video = place / camera / "undistorted.mp4"
                if camera not in cameras and video.exists():
                    cameras[camera] = value["intrinsics"] @ np.linalg.inv(value["c2w"])[:3], video
        if len(cameras) < 3:
            raise FileNotFoundError(f"{episode}: the finger markers need the videos of at least three cameras, found {len(cameras)}")
        projections = np.stack([value[0] for value in cameras.values()])
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            seen = list(pool.map(_watch, [(video, start, frames) for _, video in cameras.values()]))
        out = np.full((frames, MARKERS, 4, 3), np.nan, dtype=np.float32)
        for frame in range(frames):
            for marker in range(MARKERS):
                having = [c for c in range(len(seen)) if marker in seen[c][frame]]
                found = _triangulate(projections[having], np.stack([seen[c][frame][marker] for c in having])) if len(having) >= 3 else None
                if found is not None:
                    out[frame, marker] = found
        return {"corners": out}

    corners = _kept(episode / "robot" / "finger_markers.npz", make)["corners"]
    if len(corners) != frames:
        raise ValueError(f"{episode}: {len(corners)} frames of finger markers, {frames} of the robot")
    return corners


def touch(episode: str | Path, hands: int, videos: Sequence[str | Path] = ()) -> tuple[np.ndarray, int]:
    """Pressed cells (T, H, 2) of the whole recording, and the frame of it at which the clip starts."""
    episode = Path(episode)

    def make():
        video = next((place / "tactile.mp4" for place in _places(episode, videos) if (place / "tactile.mp4").exists()), None)
        start = _start(episode)
        if video is None:
            warnings.warn(f"{episode} has no tactile.mp4: nothing is completed between its fingers")
            return {"pressed": np.zeros((0, hands, 2), int), "start": start}
        # One-handed recordings use the second pair of sensors.
        return {"pressed": read_pressed_cells(video, start).reshape(-1, 2, 2)[:, -hands:], "start": start}

    data = _kept(episode / "robot" / "touch.npz", make)
    return data["pressed"], int(data["start"])


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _steady(corners):
    """Fill frames in which a marker was not seen, and smooth over about one frame."""
    out = corners.reshape(len(corners), -1).copy()
    for values in out.T:
        missing = np.isnan(values)
        values[missing] = np.interp(np.flatnonzero(missing), np.flatnonzero(~missing), values[~missing])
    kernel = np.exp(-0.5 * np.arange(-4, 5) ** 2)
    padded = np.pad(out, ((4, 4), (0, 0)), mode="symmetric")
    out = np.stack([np.convolve(values, kernel / kernel.sum(), "valid") for values in padded.T], 1)
    return out.reshape(corners.shape)


def pads_from_markers(corners: np.ndarray, rotation: torch.Tensor, face: torch.Tensor, facing: torch.Tensor, valid: torch.Tensor):
    """Poses of the pads (T, 2H, 3, 3) and (T, 2H, 3) by the finger markers, for the whole clip.

    ``rotation`` and ``face`` are the released ones. They only tell which marker belongs to which hand and which way
    the axes point. ``facing`` (2H,) is the sign of z that each pad faces, ``valid`` (H,) which hands there are.
    """
    rotation, face, taken = rotation.clone(), face.clone(), set()
    for hand in valid.nonzero()[:, 0].tolist():
        one, other = 2 * hand, 2 * hand + 1
        middle = 0.5 * (face[:, one] + face[:, other]).numpy()
        far = [np.nan_to_num(np.nanmedian(np.linalg.norm(corners[:, list(pair)].mean((1, 2)) - middle, axis=-1)), nan=np.inf) for pair in FINGER_MARKERS]
        # However far: some released poses are off by more than 15 cm.
        first, second = FINGER_MARKERS[int(np.argmin(far))]
        if first in taken or min(np.isfinite(corners[:, m, 0, 0]).mean() for m in (first, second)) < 0.5:
            raise ValueError(f"The finger markers of hand {hand} are not seen in enough frames")
        taken.add(first)
        a, b = _steady(corners[:, first]), _steady(corners[:, second])
        ends = a.mean(1), b.mean(1)
        apart = np.linalg.norm(ends[1] - ends[0], axis=-1)
        closing = _unit(ends[1] - ends[0])
        out_of = _unit(sum(_unit(np.cross(m[:, 1] - m[:, 0], m[:, 3] - m[:, 0])) for m in (a, b)))
        across = _unit(out_of - (out_of * closing).sum(-1, keepdims=True) * closing)
        released = rotation[:, one].numpy()
        axes = np.stack([axis * np.sign((axis * released[:, :, j]).sum(-1).mean())
                         for j, axis in enumerate((np.cross(across, closing), across, closing))], -1)
        if not np.allclose(np.linalg.det(axes), 1, atol=1e-3):
            raise ValueError(f"The markers of hand {hand} do not agree with its released pose")
        centre = 0.5 * (ends[0] + ends[1]) + PAD_ALONG_M * axes[..., 0] + PAD_ACROSS_M * axes[..., 1]
        half = 0.5 * np.maximum(apart - MARKERS_CLOSED_M, 2e-4)[:, None] * axes[..., 2] * float(facing[one])
        turned = released[0].T @ rotation[0, other].numpy()  # the other pad is fixed to the first but for its distance
        for part, pose, place in ((one, axes, centre - half), (other, axes @ turned, centre + half)):
            rotation[:, part] = torch.from_numpy(pose).to(rotation)
            face[:, part] = torch.from_numpy(place).to(face)
    return rotation, face


def felt(cells: np.ndarray, start: int, frames: int, hands: int) -> torch.Tensor:
    """Whether each hand feels the object (T, 2H), the same for both of its pads.

    The sensors are on the inner faces, so what either of them feels is between the fingers, gripped or not.
    """
    out = torch.zeros(frames, 2 * hands, dtype=torch.bool)
    seen = torch.from_numpy(cells[start:start + frames] >= 1).any(-1)
    out[:len(seen), :2 * seen.shape[1]] = seen.repeat_interleave(2, 1)
    return out

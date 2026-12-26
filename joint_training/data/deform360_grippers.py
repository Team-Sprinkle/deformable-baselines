"""Frame-aligned Deform360 gripper poses and finite tactile-pad surfaces."""

from pathlib import Path
from typing import Sequence

import numpy as np
import torch


def load_deform360_grippers(
    episode: str | Path, frame_indices: Sequence[int], *, gripper_count: int | None = None,
    expected_num_frames: int | None = None,
) -> dict[str, torch.Tensor]:
    """Return UMI pad corners in world metres, in left/right order per gripper.

    Each pad contains its first corner and the end of each adjacent edge. Its
    boundary extends half a taxel pitch beyond the outer taxel centres.
    """
    from deform360.processing.control_points_stage import (
        TAXEL_COLS,
        TAXEL_ROWS,
        _frame_controller_points,
    )
    from deform360.robot import load_robot_state

    path = Path(episode) / "robot" / "robot.npz"
    robot = load_robot_state(path, expected_num_frames=expected_num_frames)
    indices = np.asarray(frame_indices, dtype=np.int64)
    if indices.ndim != 1 or not len(indices) or indices.min() < 0 or indices.max() >= robot.num_frames:
        raise ValueError(f"Invalid gripper frame indices for {path}")
    poses = robot.T_worlds[indices]
    openings = robot.openings[indices]
    if not robot.bimanual:
        poses = poses[:, None]
        openings = openings[:, None]
    taxels = np.stack([_frame_controller_points(robot, int(frame)) for frame in indices]).reshape(
        len(indices), robot.num_grippers, TAXEL_ROWS, TAXEL_COLS, 2, 3
    )
    first = taxels[:, :, 0, 0]
    column_pitch = (taxels[:, :, 0, -1] - first) / (TAXEL_COLS - 1)
    row_pitch = (taxels[:, :, -1, 0] - first) / (TAXEL_ROWS - 1)
    corner = first - 0.5 * (column_pitch + row_pitch)
    corners = np.stack((corner, corner + TAXEL_COLS * column_pitch, corner + TAXEL_ROWS * row_pitch), axis=-2)

    count = robot.num_grippers if gripper_count is None else gripper_count
    if count < robot.num_grippers:
        raise ValueError(f"Cannot fit {robot.num_grippers} recorded grippers in {count} slots for {path}")
    pad = count - robot.num_grippers
    if pad:
        poses = np.pad(poses, ((0, 0), (0, pad), (0, 0), (0, 0)))
        poses[:, robot.num_grippers:] = np.eye(4)
        openings = np.pad(openings, ((0, 0), (0, pad)))
        corners = np.pad(corners, ((0, 0), (0, pad), (0, 0), (0, 0), (0, 0)))
    return {
        "frame_indices": torch.from_numpy(indices),
        "poses_world": torch.as_tensor(poses, dtype=torch.float32),
        "openings_m": torch.as_tensor(openings, dtype=torch.float32),
        "pad_corners_m": torch.as_tensor(corners, dtype=torch.float32),
        "valid_grippers": torch.arange(count) < robot.num_grippers,
    }

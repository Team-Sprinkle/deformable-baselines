"""Validate the official Deform360 episode using its provenance-aware readers."""

import json
from pathlib import Path

import numpy as np
from deform360 import MultiViewDataset, TactileDataset, load_robot_state

episode = Path("/workspace/data/deform360/processed/001-rope/episode_0000")
manifest = json.loads((episode / "alignment.json").read_text())
robot = load_robot_state(episode / "robot/robot.npz")
assert robot.num_frames == 258 and robot.num_grippers == 1
assert robot.actions.shape == (258, 5, 3)
assert robot.T_worlds.shape == (258, 4, 4)
assert np.isfinite(robot.actions).all() and np.isfinite(robot.T_worlds).all()
with MultiViewDataset(episode, strict_provenance=True) as views, \
        TactileDataset(episode, strict_provenance=True) as tactile:
    assert len(views) == len(tactile) == manifest["frame_count"] == 258
    assert len(views.cameras) == 2 and len(tactile.sensors) == 4
    for index in (0, len(views) // 2, len(views) - 1):
        frame, grids = views[index], tactile[index]
        assert len(frame["images"]) == 2 and len(grids) == 4
        assert all(image.shape == (720, 1280, 3) and image.dtype == np.uint8
                   for image in frame["images"])
        assert all(matrix.shape == (3, 3) for matrix in frame["intrinsics"])
        assert all(matrix.shape == (4, 4) for matrix in frame["extrinsics"])
        assert all(grid.shape == (16, 32) and grid.dtype == np.float32
                   and np.isfinite(grid).all() and np.all(grid[:, -1] == 0)
                   for grid in grids.values())
    camera_alignment = json.loads((episode / views.cameras[1] / "alignment.json").read_text())
    tactile_alignment = {
        sensor: json.loads((episode / sensor / "alignment.json").read_text())["summary"]
        for sensor in tactile.sensors
    }
    print(json.dumps({
        "status": "PASS", "frames": len(views), "cameras": views.cameras,
        "sensors": tactile.sensors, "image_shape": list(frame["images"][0].shape),
        "tactile_shape": list(next(iter(grids.values())).shape),
        "first_timestamp_us": views[0]["timestamp_us"],
        "last_timestamp_us": frame["timestamp_us"],
        "camera_alignment": camera_alignment["summary"],
        "tactile_alignment": tactile_alignment,
        "tactile_range": {sensor: [float(array.min()), float(array.max())]
                          for sensor, array in tactile.arrays.items()},
        "robot": {"actions_shape": list(robot.actions.shape),
                  "openings_m_range": [float(robot.openings.min()),
                                       float(robot.openings.max())]},
    }))

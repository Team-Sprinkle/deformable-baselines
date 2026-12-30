"""Turn a downloaded clip into what the simulator reads: rollout.npz, robot/robot.npz, the clock and metadata.json.

  bash run.sh prepare.py --clips 011-green-cloth/episode_4 --to outputs/deform360_random100/processed

The clip is cut to the frames that the dataset itself marks as the interaction (start_frame to end_frame, both included).
With --measure it also triangulates the finger markers and reads the touch sensors, one to five minutes a clip. The
simulator does that by itself on first use.
"""
import argparse, json, shutil

import numpy as np

from common import REPO, VIDEOS
from deform360.robot import RobotState, load_robot_state, save_robot_state
from joint_training.data.deform360_processed import _read_point_cloud_window

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--clips", nargs="+", required=True)
parser.add_argument("--to", required=True, help="folder below the repository")
parser.add_argument("--measure", action="store_true")
args = parser.parse_args()
for name in args.clips:
    source, out = VIDEOS / name, REPO / args.to / name
    if (out / "rollout.npz").exists():
        print(name, "is there already", flush=True)
    else:
        meta = json.loads((source / "metadata.json").read_text())
        first, last = int(meta["start_frame"]), int(meta["end_frame"])
        points, _ = _read_point_cloud_window(source / "pcd_clean.tar", first, last)  # (T, N, 3) in metres, y up
        robot = load_robot_state(source / "robot/robot.npy", trusted_legacy_pickle=True)  # a pickle: only from the pinned release
        window, seen = slice(first, last + 1), np.ones(points.shape[:2], bool)
        (out / "robot").mkdir(parents=True, exist_ok=True); (out / "cam").mkdir(exist_ok=True)
        save_robot_state(out / "robot/robot.npz", RobotState(actions=robot.actions[window], T_worlds=robot.T_worlds[window], openings=robot.openings[window], bimanual=robot.bimanual))
        shutil.copy(source / "aligned_timestamps.txt", out / "cam/aligned_timestamps.txt")
        (out / "metadata.json").write_text(json.dumps({"cameras": ["cam"], "source_start_frame": first, "source_end_frame": last, "frame_num": last - first + 1}))
        np.savez(out / "rollout.npz", object_points=points, object_visibilities=seen, object_motions_valid=seen)
        print(name, points.shape[0], "frames", points.shape[1], "points", flush=True)
    if args.measure:
        from joint_training.data.deform360_grippers import load_deform360_grippers
        from joint_training.data.deform360_hands import finger_markers, touch
        with np.load(out / "rollout.npz") as data:
            frames = len(data["object_points"])
        hands = int(load_deform360_grippers(out, range(frames), gripper_count=2, expected_num_frames=frames)["valid_grippers"].sum())
        corners = finger_markers(out, frames, (str(VIDEOS),))
        touch(out, hands, (str(VIDEOS),))
        print(name, "markers 0, 1, 8, 9 seen in this share of the frames:", np.isfinite(corners[:, [0, 1, 8, 9], 0, 0]).mean(0).round(2).tolist(), flush=True)

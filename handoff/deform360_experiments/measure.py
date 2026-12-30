"""Measure the finger markers and the touch of prepared clips once, before a training that opens the data read-only.

  bash run.sh measure.py --root /home/ubuntu/data/deformable-baselines/deform360_prepared_1pct/processed \
      --videos /home/ubuntu/data/deformable-baselines/deform360_processed_1pct/processed
"""
import argparse
from pathlib import Path

import numpy as np

from common import VIDEOS
from joint_training.data.deform360_grippers import load_deform360_grippers
from joint_training.data.deform360_hands import finger_markers, touch
from joint_training.data.deform360_scene import Deform360SceneConfig, deform360_scene

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--videos", nargs="*", default=[])
args = parser.parse_args()
roots = (*args.videos, str(VIDEOS))
for episode in sorted(args.root.glob("*/episode_*")):
    with np.load(episode / "rollout.npz") as data:
        frames = len(data["object_points"])
    hands = int(load_deform360_grippers(episode, range(frames), gripper_count=2, expected_num_frames=frames)["valid_grippers"].sum())
    corners = finger_markers(episode, frames, roots)
    pressed, start = touch(episode, hands, roots)
    try:
        deform360_scene(episode, range(frames), frames, config=Deform360SceneConfig(pads_from="markers", touch_from="tactile", video_roots=roots))
        result = "ok"
    except ValueError as error:
        result = f"NOT USABLE with markers: {error}"
    print(f"{episode.parent.name}/{episode.name} {frames} frames, {hands} hands, markers 0, 1, 8, 9 seen {np.isfinite(corners[:, [0, 1, 8, 9], 0, 0]).mean(0).round(2).tolist()}, touch {len(pressed)}: {result}", flush=True)

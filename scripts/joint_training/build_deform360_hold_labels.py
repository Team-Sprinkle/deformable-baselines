"""Write per-frame grasp labels from the tactile videos of prepared Deform360 episodes."""

import argparse
import json
from pathlib import Path

import numpy as np

from joint_training.data.deform360_tactile import load_holds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Prepared processed/ root")
    parser.add_argument("--output", type=Path, required=True, help="Directory for <object>/<episode>.npz labels")
    args = parser.parse_args()
    for path in sorted(args.prepared.glob("*/episode_*/metadata.json")):
        meta = json.loads(path.read_text())
        with np.load(path.parent / "robot/robot.npz", allow_pickle=False) as robot:
            grippers = 2 if bool(robot["bimanual"]) else 1
        name = path.parent.relative_to(args.prepared)
        try:
            held = load_holds(meta["source_episode"], meta["source_start_frame"], meta["source_end_frame"], grippers)
        except (ValueError, OSError) as error:
            print(f"SKIP {name}: {error}", flush=True)
            continue
        output = args.output / name.with_suffix(".npz")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, held=held, source_start_frame=meta["source_start_frame"])
        print(f"{name} frames {len(held)} held {held.mean(0).round(2).tolist()}", flush=True)


if __name__ == "__main__":
    main()

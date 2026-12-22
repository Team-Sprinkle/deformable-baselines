#!/usr/bin/env python3
"""Prepare a pinned Deform360 processed subset for unified training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from joint_training.data.deform360_processed import prepare_processed_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--trusted-legacy-robot-pickle",
        action="store_true",
        help="Trust robot.npy files from the pinned public dataset release.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_root = Path(args.source).resolve()
    output_root = Path(args.output).resolve()
    selected = config["episodes"][: args.limit]
    prepared = []
    for index, episode in enumerate(selected, start=1):
        relative = Path(episode["path"])
        result = prepare_processed_episode(
            source_root / relative,
            output_root / relative,
            trusted_legacy_robot_pickle=args.trusted_legacy_robot_pickle,
            overwrite=args.overwrite,
        )
        prepared.append({"path": str(relative), **result})
        print(
            f"[{index}/{len(selected)}] {relative}: "
            f"{result['frame_num']} frames, {result['object_point_count']} points"
        )

    manifest = {
        "source_config": str(config_path),
        "source_root": str(source_root),
        "prepared_episode_count": len(prepared),
        "episodes": prepared,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "prepared_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"prepared_episode_count": len(prepared)}, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a stable PhysGM scene-list file from an extracted PhysAssets tree."""

from __future__ import annotations

import argparse
import json

from joint_training.data import write_physassets_data_list


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Extracted PhysAssets root")
    parser.add_argument("--output", required=True, help="Output text manifest")
    parser.add_argument(
        "--allow-missing-physics",
        action="store_true",
        help="Include scenes without physical.json",
    )
    args = parser.parse_args()
    stats = write_physassets_data_list(
        args.root,
        args.output,
        require_physics=not args.allow_missing_physics,
    )
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()

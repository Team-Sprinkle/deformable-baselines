#!/usr/bin/env python3
"""Launch the original 3D Gaussian Splatting trainer on a generated dataset."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True, help="gaussian-splatting checkout")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    repo = args.repo.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    trainer = repo / "train.py"
    if not trainer.is_file():
        parser.error(f"3DGS train.py not found: {trainer}")
    for name in ("transforms_train.json", "transforms_test.json"):
        if not (dataset / name).is_file():
            parser.error(f"dataset is missing {name}: {dataset}")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    output.mkdir(parents=True, exist_ok=True)

    command = [
        args.python,
        str(trainer),
        "-s",
        str(dataset),
        "-m",
        str(output),
        "--iterations",
        str(args.iterations),
        "--eval",
    ]
    if args.white_background:
        command.append("--white_background")
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]
    command.extend(args.extra)
    print("[static-data] 3DGS command:", shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=repo, env=os.environ.copy(), check=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Orchestrate static multi-view rendering, validation, and optional 3DGS training."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def blender_binary(requested: str | None) -> str:
    candidate = requested or os.environ.get("BLENDER_BIN") or shutil.which("blender")
    if not candidate:
        raise SystemExit("Blender was not found. Install Blender or pass --blender /path/to/blender.")
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--asset", type=Path)
    source.add_argument("--primitive", choices=("cube", "uv_sphere", "ico_sphere", "monkey"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender")
    parser.add_argument("--train-views", type=int, default=120)
    parser.add_argument("--test-views", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=800)
    parser.add_argument("--target-extent", type=float, default=2.0)
    parser.add_argument("--camera-radius", type=float, default=4.0)
    parser.add_argument("--elevation-min", type=float, default=-20.0)
    parser.add_argument("--elevation-max", type=float, default=75.0)
    parser.add_argument("--focal-length", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    parser.add_argument("--cycles-samples", type=int, default=64)
    parser.add_argument("--with-depth", action="store_true")
    parser.add_argument("--with-normal", action="store_true")
    parser.add_argument("--without-mask", action="store_true")
    parser.add_argument("--physical-size", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gaussian-repo", type=Path)
    parser.add_argument("--gaussian-output", type=Path)
    parser.add_argument("--gaussian-iterations", type=int, default=30_000)
    parser.add_argument("--gaussian-python", default=sys.executable)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if args.gaussian_output and not args.gaussian_repo:
        parser.error("--gaussian-output requires --gaussian-repo")
    if output.exists() and not output.is_dir():
        parser.error(f"output exists and is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            parser.error(f"output is not empty (pass --overwrite to replace it): {output}")
        if output == Path(output.anchor) or len(output.parts) < 3:
            parser.error(f"refusing to replace an unsafe output path: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    command = [
        blender_binary(args.blender),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(SCRIPT_DIR / "render_blender.py"),
        "--",
        "--output",
        str(output),
        "--train-views",
        str(args.train_views),
        "--test-views",
        str(args.test_views),
        "--resolution",
        str(args.resolution),
        "--target-extent",
        str(args.target_extent),
        "--camera-radius",
        str(args.camera_radius),
        "--elevation-min",
        str(args.elevation_min),
        "--elevation-max",
        str(args.elevation_max),
        "--focal-length",
        str(args.focal_length),
        "--seed",
        str(args.seed),
        "--engine",
        args.engine,
        "--cycles-samples",
        str(args.cycles_samples),
    ]
    if args.asset:
        command.extend(("--asset", str(args.asset.expanduser().resolve())))
    else:
        command.extend(("--primitive", args.primitive))
    if args.with_depth:
        command.append("--with-depth")
    if args.with_normal:
        command.append("--with-normal")
    if args.without_mask:
        command.append("--without-mask")
    if args.physical_size:
        command.extend(("--physical-size", *(str(value) for value in args.physical_size)))

    print("[static-data] launching Blender", flush=True)
    subprocess.run(command, check=True)
    subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "validate_dataset.py"), str(output), "--write-report"],
        check=True,
    )

    if args.gaussian_repo:
        gaussian_output = (
            args.gaussian_output.expanduser().resolve()
            if args.gaussian_output
            else output.parent / f"{output.name}_3dgs"
        )
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "train_3dgs.py"),
                "--repo",
                str(args.gaussian_repo.expanduser().resolve()),
                "--dataset",
                str(output),
                "--output",
                str(gaussian_output),
                "--iterations",
                str(args.gaussian_iterations),
                "--python",
                args.gaussian_python,
            ],
            check=True,
        )
    print(f"[static-data] complete: {output}", flush=True)


if __name__ == "__main__":
    main()

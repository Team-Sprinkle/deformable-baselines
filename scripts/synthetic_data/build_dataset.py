#!/usr/bin/env python3
"""Build and validate a Blender-generated dynamic RGB-D dataset."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def executable(requested: str | None, environment_name: str, fallback: str) -> str:
    candidate = requested or os.environ.get(environment_name) or shutil.which(fallback)
    if not candidate:
        raise SystemExit(
            f"{fallback} was not found. Pass the corresponding command-line option "
            f"or use docker/synthetic_data/Dockerfile."
        )
    return candidate


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and not output.is_dir():
        raise SystemExit(f"output exists and is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise SystemExit(f"output is not empty (pass --overwrite): {output}")
        if output == Path(output.anchor) or len(output.parts) < 3:
            raise SystemExit(f"refusing to replace unsafe output path: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


def encode_videos(output: Path, fps: int, ffmpeg: str) -> None:
    for camera_index in range(3):
        image_pattern = output / "color" / str(camera_index) / "%d.png"
        video_path = output / "color" / f"{camera_index}.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(image_pattern),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a PhysTwin/EMPM-style synthetic dynamic RGB-D sequence."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", choices=("cloth_push",), default="cloth_push")
    parser.add_argument("--blender")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--resolution",
        type=int,
        help="deprecated square-resolution shortcut; overrides --width and --height",
    )
    parser.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    parser.add_argument("--cycles-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--without-video", action="store_true")
    parser.add_argument("--save-blend", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.frames < 8:
        parser.error("--frames must be at least 8")
    if args.resolution is not None:
        args.width = args.resolution
        args.height = args.resolution
    if args.fps <= 0 or args.width < 32 or args.height < 32:
        parser.error("--fps must be positive and image dimensions must be at least 32")

    output = args.output.expanduser().resolve()
    prepare_output(output, args.overwrite)
    blender = executable(args.blender, "BLENDER_BIN", "blender")

    command = [
        blender,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(SCRIPT_DIR / "render_blender.py"),
        "--",
        "--output",
        str(output),
        "--scenario",
        args.scenario,
        "--frames",
        str(args.frames),
        "--fps",
        str(args.fps),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--engine",
        args.engine,
        "--cycles-samples",
        str(args.cycles_samples),
        "--seed",
        str(args.seed),
    ]
    if args.save_blend:
        command.append("--save-blend")

    print("[synthetic-data] launching Blender", flush=True)
    subprocess.run(command, check=True)

    if not args.without_video:
        ffmpeg = executable(args.ffmpeg, "FFMPEG_BIN", "ffmpeg")
        print("[synthetic-data] encoding camera videos", flush=True)
        encode_videos(output, args.fps, ffmpeg)

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "validate_dataset.py"),
            str(output),
            "--write-report",
        ],
        check=True,
    )
    print(f"[synthetic-data] complete: {output}", flush=True)


if __name__ == "__main__":
    main()

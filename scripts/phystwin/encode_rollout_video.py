#!/usr/bin/env python3
"""Encode verified PhysTwin view-0 rollout renders as MP4 videos."""
import argparse
import json
from pathlib import Path

import cv2

parser = argparse.ArgumentParser()
parser.add_argument("cases", nargs="*", default=["single_lift_rope"])
args = parser.parse_args()
source_root = Path("/workspace/PhysTwin")
data_root = Path("/workspace/sample/data/different_types")
output_root = Path("/workspace/outputs")
allowed = {
    line.split(",", 1)[0]
    for line in (source_root / "data_config.csv").read_text().splitlines()
    if line
}

for case in args.cases:
    if case not in allowed:
        raise SystemExit(f"Unknown PhysTwin case: {case}")
    split = json.loads((data_root / case / "split.json").read_text())
    frame_count = split["frame_len"]
    metadata_path = data_root / case / "metadata.json"
    if metadata_path.exists():
        fps = json.loads(metadata_path.read_text())["fps"]
    else:
        config = "cloth.yaml" if "cloth" in case or "package" in case else "real.yaml"
        fps = next(
            int(line.split(":", 1)[1].strip())
            for line in (source_root / "configs" / config).read_text().splitlines()
            if line.startswith("FPS:")
        )
    frames = output_root / "gaussian_output_dynamic" / case / "0"
    destination = output_root / "videos" / f"{case}_view0.mp4"
    destination.parent.mkdir(parents=True, exist_ok=True)

    first = cv2.imread(str(frames / "00000.png"), cv2.IMREAD_COLOR)
    if first is None:
        raise SystemExit(f"Missing first rendered frame for {case}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"OpenCV could not open MP4 writer for {case}")
    for index in range(frame_count):
        frame = cv2.imread(str(frames / f"{index:05d}.png"), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (height, width):
            writer.release()
            raise SystemExit(f"Missing or wrong-size frame {index} for {case}")
        writer.write(frame)
    writer.release()

    capture = cv2.VideoCapture(str(destination))
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    if decoded != frame_count:
        raise SystemExit(f"Expected {frame_count} decoded frames for {case}, found {decoded}")
    print(f"PASS: {destination} — {decoded} frames, {fps} fps, {width}x{height}, {destination.stat().st_size} bytes", flush=True)

#!/usr/bin/env python3
"""Validate a rendered NeRF/3DGS static dataset using only the standard library."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"not a valid PNG: {path}")
    return struct.unpack(">II", header[16:24])


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def validate_matrix(matrix: object, label: str) -> list[float]:
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise ValueError(f"{label}: transform_matrix must contain four rows")
    values = []
    for row in matrix:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError(f"{label}: every transform row must contain four values")
        values.extend(row)
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        raise ValueError(f"{label}: transform contains non-finite values")
    if any(abs(float(matrix[3][index]) - expected) > 1e-5 for index, expected in enumerate((0, 0, 0, 1))):
        raise ValueError(f"{label}: invalid homogeneous transform bottom row")
    return [float(matrix[index][3]) for index in range(3)]


def validate_split(root: Path, split: str, expected_size: tuple[int, int] | None) -> dict:
    transform_path = root / f"transforms_{split}.json"
    payload = load_json(transform_path)
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"{transform_path}: frames must be a list")
    width = payload.get("w")
    height = payload.get("h")
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValueError(f"{transform_path}: integer w and h are required")
    declared_size = (width, height)
    if expected_size is not None and declared_size != expected_size:
        raise ValueError(f"train/test resolution mismatch: {expected_size} vs {declared_size}")

    seen_paths = set()
    positions = []
    for index, frame in enumerate(frames):
        label = f"{split}[{index}]"
        if not isinstance(frame, dict) or not isinstance(frame.get("file_path"), str):
            raise ValueError(f"{label}: file_path is required")
        relative = frame["file_path"]
        if relative in seen_paths:
            raise ValueError(f"{label}: duplicate file_path {relative}")
        seen_paths.add(relative)
        image_path = root / f"{relative.removeprefix('./')}.png"
        if not image_path.is_file():
            raise ValueError(f"{label}: missing image {image_path}")
        if png_size(image_path) != declared_size:
            raise ValueError(f"{label}: image resolution does not match JSON")
        positions.append(validate_matrix(frame.get("transform_matrix"), label))

    unique_positions = {tuple(round(value, 6) for value in position) for position in positions}
    if len(unique_positions) != len(positions):
        raise ValueError(f"{split}: duplicate camera positions detected")
    return {"frames": len(frames), "resolution": list(declared_size)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"dataset directory does not exist: {root}")
    metadata = load_json(root / "metadata.json")
    train = validate_split(root, "train", None)
    test = validate_split(root, "test", tuple(train["resolution"]))

    passes = metadata.get("render", {}).get("passes", [])
    missing_passes = []
    for pass_name, extension in (("mask", ".png"), ("depth", ".exr"), ("normal", ".exr")):
        if pass_name not in passes:
            continue
        for split, count in (("train", train["frames"]), ("test", test["frames"])):
            for index in range(count):
                path = root / pass_name / split / f"{index:04d}{extension}"
                if not path.is_file() or path.stat().st_size == 0:
                    missing_passes.append(str(path))
    if missing_passes:
        preview = "\n".join(missing_passes[:10])
        raise ValueError(f"missing or empty render passes:\n{preview}")

    report = {
        "valid": True,
        "dataset": str(root),
        "train": train,
        "test": test,
        "passes": passes,
        "source_sha256": metadata.get("source", {}).get("sha256"),
    }
    if args.write_report:
        (root / "validation_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download and verify the pinned Deform360 processed POC subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    patterns = [f"{episode['path']}/*" for episode in config["episodes"]]
    snapshot_download(
        repo_id=config["repo_id"],
        repo_type=config["repo_type"],
        revision=config["revision"],
        local_dir=output,
        allow_patterns=patterns,
        max_workers=args.workers,
    )

    files = [
        path
        for path in output.rglob("*")
        if path.is_file()
        and ".cache" not in path.parts
        and path.name != ".complete.json"
    ]
    actual_bytes = sum(path.stat().st_size for path in files)
    if len(files) != int(config["expected_file_count"]):
        raise RuntimeError(
            f"Expected {config['expected_file_count']} files, found {len(files)}"
        )
    if actual_bytes != int(config["expected_bytes"]):
        raise RuntimeError(
            f"Expected {config['expected_bytes']} bytes, found {actual_bytes}"
        )
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    completion = {
        "repo_id": config["repo_id"],
        "revision": config["revision"],
        "selected_episode_count": len(config["episodes"]),
        "file_count": len(files),
        "bytes": actual_bytes,
        "config_sha256": config_sha256,
    }
    (output / ".complete.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(completion, sort_keys=True))


if __name__ == "__main__":
    main()

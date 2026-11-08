"""Download only official 001-rope episode 0, two cameras, and four tactile sensors."""

import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "brownu/deform360"
REVISION = "5ea8c5d3fc7b4a7b4f9f921f2ceb1de24610f6a4"
PREFIX = "raw/001-rope/"
CAMERAS = ("brics-odroid-001_cam0", "brics-odroid-001_cam1")
SENSORS = (
    "brics-odroid_tactilel_left",
    "brics-odroid_tactilel_right",
    "brics-odroid_tactiler_left",
    "brics-odroid_tactiler_right",
)


def listing(api, directory):
    return {entry.path: entry.size for entry in api.list_repo_tree(
        REPO, repo_type="dataset", revision=REVISION, path_in_repo=directory
    ) if hasattr(entry, "size")}


def first_stem(entries, directory, suffix):
    names = sorted(path for path in entries if path.endswith(suffix)
                   and Path(path).parent.as_posix() == directory)
    if not names:
        raise RuntimeError(f"No {suffix} under {directory}")
    return str(Path(names[0]).with_suffix(""))


def main():
    api = HfApi()
    selected = {}
    for name in CAMERAS:
        directory = PREFIX + name
        entries = listing(api, directory)
        stem = first_stem(entries, directory, ".mp4")
        for suffix in (".mp4", ".txt"):
            path = stem + suffix
            selected[path] = entries[path]
    for name in SENSORS:
        directory = PREFIX + name
        entries = listing(api, directory)
        stem = first_stem(entries, directory, ".txt")
        for suffix in (".txt", ".npy"):
            path = stem + suffix
            selected[path] = entries[path]
        medians = sorted(path for path in entries if Path(path).name.startswith("median_")
                         and path.endswith(".npy"))
        if len(medians) != 1:
            raise RuntimeError(f"Expected one median under {directory}: {medians}")
        selected[medians[0]] = entries[medians[0]]
    for path, size in listing(api, PREFIX + "calibration_refined").items():
        selected[path] = size
    metadata = PREFIX + "metadata.json"
    selected[metadata] = listing(api, PREFIX)[metadata]

    total = sum(selected.values())
    print(json.dumps({"revision": REVISION, "files": selected, "total_bytes": total},
                     indent=2), flush=True)
    if total > 50_000_000:
        raise RuntimeError("Selected download exceeds the 50 MB sample limit")

    output = Path("/workspace/data/deform360")
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                      local_dir=output, allow_patterns=list(selected), max_workers=4)
    missing = [path for path, size in selected.items()
               if not (output / path).is_file() or (output / path).stat().st_size != size]
    if missing:
        raise RuntimeError(f"Missing or size-mismatched downloads: {missing}")
    print(json.dumps({"download": "PASS", "files": len(selected), "bytes": total}))


if __name__ == "__main__":
    main()

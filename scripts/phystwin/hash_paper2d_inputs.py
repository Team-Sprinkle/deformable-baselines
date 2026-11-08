#!/usr/bin/env python3
"""Hash the exact released inputs selected for the 22-scene 2D evaluation."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/phystwin"
MANIFESTS = (
    ROOT / "scripts/phystwin/paper2d_data_members.txt",
    ROOT / "scripts/phystwin/paper2d_cfg_members.txt",
    ROOT / "scripts/phystwin/paper2d_gaussian_members.txt",
)
OUT = ROOT / "scripts/phystwin/paper2d_inputs.sha256"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


paths = sorted({name for manifest in MANIFESTS for name in manifest.read_text().splitlines() if name})
with OUT.open("w") as handle:
    for name in paths:
        path = DATA / name
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")
        handle.write(f"{digest(path)}  {name}\n")
print(f"Hashed {len(paths)} selected inputs into {OUT}")

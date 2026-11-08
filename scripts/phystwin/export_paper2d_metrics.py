#!/usr/bin/env python3
"""Export the official 22-scene 2D text table as machine-readable JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "outputs/phystwin/results/output_dynamic.txt"
destination = ROOT / "outputs/phystwin/metrics_2d_all.json"
names = (
    "psnr_train", "ssim_train", "lpips_train", "iou_train",
    "psnr_test", "ssim_test", "lpips_test", "iou_test",
)
scenes = {}
overall = None
for line in source.read_text().splitlines():
    if line.count("|") != 8:
        continue
    fields = [item.strip() for item in line.split("|")]
    if fields[0] == "Scene":
        continue
    metrics = dict(zip(names, map(float, fields[1:])))
    if fields[0] == "OVERALL":
        overall = metrics
    else:
        scenes[fields[0]] = metrics
if len(scenes) != 22 or overall is None:
    raise SystemExit(f"Incomplete official table: {len(scenes)} scenes")
destination.write_text(json.dumps({"source": str(source.relative_to(ROOT)), "scene_count": 22,
                                   "overall": overall, "scenes": scenes}, indent=2) + "\n")
print(f"Exported {len(scenes)} official scene rows to {destination}")

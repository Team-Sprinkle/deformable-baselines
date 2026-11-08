"""Check PhysTwin's raw RGB-D lifting against its released rope point clouds."""

import json
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np


root = Path("/workspace/sample/data/different_types/single_lift_rope")
sys.argv = ["data_process_pcd.py", "--base_path", str(root.parent),
            "--case_name", root.name]
module = runpy.run_path("/workspace/PhysTwin/data_process/data_process_pcd.py")
get_pcd_from_data = module["get_pcd_from_data"]
with (root / "metadata.json").open() as source:
    metadata = json.load(source)
with (root / "calibrate.pkl").open("rb") as source:
    c2ws = pickle.load(source)
intrinsics = np.asarray(metadata["intrinsics"])

results = {}
for frame in (0,):
    actual = get_pcd_from_data(str(root), frame, len(c2ws), intrinsics, c2ws)
    with np.load(root / "pcd" / f"{frame}.npz") as reference:
        for key, value in zip(("points", "colors", "masks"), actual):
            expected = reference[key]
            assert value.shape == expected.shape, (frame, key)
            if key == "masks":
                difference = int(np.count_nonzero(value != expected))
            else:
                difference = float(np.max(np.abs(value - expected)))
                if key == "points":
                    valid = reference["masks"]
                    results[f"frame_{frame}_points_valid_max_abs_difference"] = float(
                        np.max(np.abs(value[valid] - expected[valid])))
            results[f"frame_{frame}_{key}_max_abs_difference"] = difference
status = "PASS" if all(value < 1e-6 for value in results.values()) else "MISMATCH"
print(json.dumps({"status": status, "frames": [0],
                  "result": results}, indent=2))

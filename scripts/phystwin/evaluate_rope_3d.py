"""Evaluate released rope inference and local rollout with PhysTwin's 3D protocol."""

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from evaluate_chamfer import evaluate_prediction as evaluate_chamfer


root = Path("/workspace/sample")
scene = root / "data/different_types/single_lift_rope"
with (scene / "split.json").open() as source:
    split = json.load(source)
with (scene / "final_data.pkl").open("rb") as source:
    data = pickle.load(source)
with (scene / "gt_track_3d.pkl").open("rb") as source:
    gt_track = pickle.load(source)
with (root / "experiments/single_lift_rope/inference.pkl").open("rb") as source:
    official = pickle.load(source)
local = np.load("/workspace/outputs/single_lift_rope/checkpoint_rollout_50frames.npy")


def track_error(vertices, start, end):
    mask = ~np.isnan(gt_track[0]).any(axis=1)
    _, indices = KDTree(vertices[0]).query(gt_track[0][mask])
    errors = []
    for frame in range(start, end):
        valid = ~np.isnan(gt_track[frame][mask]).any(axis=1)
        observed = gt_track[frame][mask][valid]
        predicted = vertices[frame][indices][valid]
        errors.append(float(np.linalg.norm(predicted - observed, axis=1).mean())
                      if len(observed) else 0.0)
    return float(np.mean(errors))


results = {}
surface_count = data["object_points"].shape[1] + data["surface_points"].shape[0]
for name, vertices in (("official_released", official), ("local_rollout", local)):
    assert vertices.shape == (split["frame_len"], 2148, 3)
    metrics = {}
    for part, start, end in (("train", 1, split["train"][1]),
                             ("test", split["train"][1], split["test"][1])):
        chamfer = evaluate_chamfer(start, end, vertices,
                                   data["object_points"],
                                   data["object_visibilities"],
                                   data["object_motions_valid"],
                                   data["object_points"].shape[1],
                                   surface_count)
        metrics[part] = {"frames": end - start,
                         "chamfer_m": float(chamfer["chamfer_error"]),
                         "track_error_m": track_error(vertices, start, end)}
    results[name] = metrics
results["local_vs_official"] = {
    "max_abs_position_difference_m": float(np.max(np.abs(local - official))),
    "mean_abs_position_difference_m": float(np.mean(np.abs(local - official))),
}
destination = Path("/workspace/outputs/single_lift_rope/metrics_3d.json")
destination.write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps({"status": "PASS", "output": str(destination), "results": results}, indent=2))

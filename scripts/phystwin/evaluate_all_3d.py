"""Run PhysTwin's released 3D evaluation protocol on all available cases."""

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from evaluate_chamfer import evaluate_prediction as evaluate_chamfer


root = Path("/workspace/sample")
scenes = sorted((root / "data/different_types").iterdir())
results = {}


def track_error(vertices, gt_track, start, end):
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


for scene in scenes:
    if not scene.is_dir():
        continue
    required = [scene / name for name in ("final_data.pkl", "split.json", "gt_track_3d.pkl")]
    inference = root / "experiments" / scene.name / "inference.pkl"
    if not all(path.is_file() for path in required + [inference]):
        continue
    with (scene / "final_data.pkl").open("rb") as source:
        data = pickle.load(source)
    with (scene / "split.json").open() as source:
        split = json.load(source)
    with (scene / "gt_track_3d.pkl").open("rb") as source:
        gt_track = pickle.load(source)
    with inference.open("rb") as source:
        vertices = pickle.load(source)
    assert vertices.shape[0] == split["frame_len"], scene.name
    surface_count = data["object_points"].shape[1] + data["surface_points"].shape[0]
    scene_results = {}
    for part, start, end in (("train", 1, split["train"][1]),
                             ("test", split["train"][1], split["test"][1])):
        chamfer = evaluate_chamfer(start, end, vertices,
                                   data["object_points"],
                                   data["object_visibilities"],
                                   data["object_motions_valid"],
                                   data["object_points"].shape[1],
                                   surface_count)
        scene_results[part] = {
            "frames": end - start,
            "chamfer_m": float(chamfer["chamfer_error"]),
            "track_error_m": track_error(vertices, gt_track, start, end),
        }
    results[scene.name] = scene_results
    print(json.dumps({"case": scene.name, **scene_results}), flush=True)

assert results, "no complete cases found"
summary = {part: {
    metric: float(np.mean([value[part][metric] for value in results.values()]))
    for metric in ("chamfer_m", "track_error_m")
} for part in ("train", "test")}
out = {"status": "PASS", "case_count": len(results),
       "scene_mean": summary, "cases": results}
destination = Path("/workspace/outputs/metrics_3d_all.json")
destination.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({"status": "PASS", "case_count": len(results),
                  "scene_mean": summary, "output": str(destination)}, indent=2))

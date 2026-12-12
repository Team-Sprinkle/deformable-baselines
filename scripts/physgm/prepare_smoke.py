#!/usr/bin/env python3
import argparse
import json
import os
import shutil

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-scene", required=True)
    parser.add_argument("--output-scene", required=True)
    parser.add_argument("--max-gaussians", type=int, default=20000)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--frame-dt", type=float, default=4e-2)
    args = parser.parse_args()

    os.makedirs(args.output_scene, exist_ok=True)
    source_ply = os.path.join(args.source_scene, "point_clouds.ply")
    ply = PlyData.read(source_ply)
    vertices = ply["vertex"].data
    if len(vertices) > args.max_gaussians:
        opacity = np.asarray(vertices["opacity"])
        opacity_probability = 1.0 / (1.0 + np.exp(-opacity))
        eligible = np.flatnonzero(opacity_probability > 0.02)
        rng = np.random.default_rng(0)
        indices = rng.choice(
            eligible,
            size=min(args.max_gaussians, len(eligible)),
            replace=False,
        )
        vertices = vertices[indices]
    PlyData(
        [PlyElement.describe(vertices, "vertex")],
        text=False,
        byte_order="<",
    ).write(os.path.join(args.output_scene, "point_clouds.ply"))

    with open(
        os.path.join(args.source_scene, "sim_config_merged.json"),
        "r",
        encoding="utf-8",
    ) as handle:
        config = json.load(handle)
    config["frame_num"] = args.frames
    config["frame_dt"] = args.frame_dt
    config["n_grid"] = 50
    config.pop("particle_filling", None)
    with open(
        os.path.join(args.output_scene, "sim_config_merged.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(config, handle, indent=2)

    for filename in ("predicted_phys.json", "run_summary.json"):
        source = os.path.join(args.source_scene, filename)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(args.output_scene, filename))
    print(
        json.dumps(
            {
                "gaussians": len(vertices),
                "frames": args.frames,
                "frame_dt": args.frame_dt,
                "particle_filling": False,
            }
        )
    )


if __name__ == "__main__":
    main()

"""Fit one E per Deform360 clip to its trajectory through the shared simulator. No PhysGM.

This is the smallest overfitting test: if it cannot lower the error by changing E
alone, predicting E with a network cannot either. ``--steps 0`` only evaluates.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from joint_training.data.deform360_scene import deform360_scene, lift_to_table
from joint_training.empm_simulator import EMPMSimulatorConfig


def load(episode: Path, labels: Path | None):
    with np.load(episode / "rollout.npz", allow_pickle=False) as data:
        points = lift_to_table(torch.from_numpy(data["object_points"]).float())
        valid = torch.from_numpy(data["object_visibilities"] & data["object_motions_valid"])
    frames = len(points)
    path = None if labels is None else labels / episode.parent.name / f"{episode.name}.npz"
    scene, _ = deform360_scene(episode, range(frames), frames, hold_labels=path)
    return points[None].cuda(), valid[None].cuda(), {key: value[None].cuda() for key, value in scene.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--frames", type=int, help="Fit on this many first frames; the full clip is always evaluated")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.3, help="Adam step in log E")
    parser.add_argument("--E-kpa", type=float, default=200.0)
    parser.add_argument("--density", type=float, default=2000.0)
    parser.add_argument("--materials", type=Path, help="JSON of E_kpa and density per object, instead of the two flags above")
    parser.add_argument("--hold-labels", type=Path, help="Tactile labels, used while fitting and never while evaluating")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = []
    materials = json.loads(args.materials.read_text()) if args.materials else {}
    for episode in args.episodes:
        points, valid, scene = load(episode, args.hold_labels)
        total = points.shape[1]
        frames = min(args.frames or total, total)
        material = materials[episode.parent.name] if args.materials else {"E_kpa": args.E_kpa, "density": args.density}
        log_E = torch.nn.Parameter(torch.tensor([material["E_kpa"] / 1000]).cuda().log())
        nu = torch.tensor([0.3]).cuda()

        def run(count, training):
            config = EMPMSimulatorConfig(max_frames=max(count, 2), density=material["density"], train_with_hold_labels=training and args.hold_labels is not None)
            simulator = config.build().train(training)
            batch = {"scene": scene, "rollout": {
                "object_points_m": points[:, :count], "controller_points_m": points[:, :count, :1],
                "point_visibility": valid[:, :count], "motion_valid": valid[:, :count]}}
            return simulator({"empm_E_mpa": log_E.exp(), "empm_nu": nu}, batch)

        def errors(output, count):
            distance = (output["object_points_m"] - points[:, :count]).norm(dim=-1) * 1000
            mask = valid[:, :count].clone()
            mask[:, 0] = False
            return distance, mask

        def evaluate():
            began = time.time()
            with torch.no_grad():
                output = run(total, False)
                distance, mask = errors(output, total)
            late = total * 7 // 10
            row = {"E_kpa": log_E.exp().item() * 1000, "mean_mm": distance[mask].mean().item(),
                   "last30pct_mm": distance[:, late:][mask[:, late:]].mean().item(), "seconds": round(time.time() - began, 1),
                   "particles": int(output["simulated_particles"]), "grasped_frames": output["grasped_frames"].item()}
            if frames < total:
                row["unseen_frames_mm"] = distance[:, frames:][mask[:, frames:]].mean().item()
            return row

        row = {"episode": "/".join(episode.parts[-2:]), "density": material["density"], "frames": total, "fit_frames": frames, "before": evaluate(), "steps": []}
        print("RES", row["episode"], "before", row["before"], flush=True)
        optimizer = torch.optim.Adam([log_E], lr=args.lr)
        for step in range(args.steps):
            began = time.time()
            optimizer.zero_grad()
            distance, mask = errors(run(frames, True), frames)
            loss = distance[mask].mean()
            loss.backward()
            row["steps"].append({"E_kpa": log_E.exp().item() * 1000, "loss_mm": loss.item(), "grad": log_E.grad.item(),
                                 "seconds": round(time.time() - began, 1), "memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
            print("RES", step, row["steps"][-1], flush=True)
            optimizer.step()
        if args.steps:
            row["after"] = evaluate()
            print("RES", row["episode"], "after", row["after"], flush=True)
        report.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Compare one shared contact law with the 75 mm EMPM box and a no-motion baseline. No training."""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from joint_training.data.deform360_grippers import load_deform360_grippers
from joint_training.data.deform360_tactile import load_holds
from joint_training.empm_contacts import deform360_jaw_taxels, deform360_jaw_tracks, jaw_contact_mask
from joint_training.empm_native_simulator import NativeEMPMSimulator
from joint_training.surface_contact import CUBE, SPHERE, SurfacePatches, pad_patches, rollout

BOX_HALF_WIDTH_M = 0.075
# The capture box floor. The lowest object points sit between -10 and -13 mm in
# nearly every prepared clip, whatever the object.
DEFORM360_FLOOR_Y_M = -0.012


def as_points(tracks, radius, shape, bonded, body=None):
    count = tracks.shape[1]
    radius = torch.as_tensor(radius, dtype=torch.float32, device=tracks.device).expand(count)
    body = torch.arange(count, device=tracks.device) if body is None else body
    return SurfacePatches(tracks, torch.zeros_like(tracks), radius, body, shape, bonded)


def calibrated_pads(grippers, closed_opening_m):
    """Place pads so that they touch at one dataset-wide marker distance.

    The released URDF mapping clips the opening at 40 mm and lets the two pads
    cross. The recorded opening is a marker distance, so the pad gap differs from
    it by a constant that belongs to the gripper, never to the object.
    """
    valid = grippers["valid_grippers"]
    corners = grippers["pad_corners_m"][:, valid].clone()
    axis = grippers["poses_world"][:, valid, :3, 0]
    signed = ((corners[:, :, 1, 0] - corners[:, :, 0, 0]) * axis).sum(-1)
    gap = (grippers["openings_m"][:, valid] - closed_opening_m).clamp_min(2e-4)
    shift = 0.5 * (gap - signed)[..., None, None] * axis[:, :, None]
    corners[:, :, 0] -= shift
    corners[:, :, 1] += shift
    return corners.flatten(1, 2)


def densify(points, spacing=0.0025, reach=0.012, rounds=3):
    """Extra particles between neighbouring observed points.

    MPM tears where a grid cell holds about one particle. Sheets are observed at
    roughly 5 mm spacing, so midpoints are added until gaps are near ``spacing``.
    """
    cloud = points
    for _ in range(rounds):
        added = []
        for start in range(0, len(cloud), 4096):
            chunk = cloud[start:start + 4096]
            distance, index = torch.cdist(chunk, cloud).topk(min(9, len(cloud)), largest=False)
            middle = (chunk[:, None] + cloud[index]) / 2
            added.append(middle[(distance > 1.5 * spacing) & (distance < reach)])
        added = torch.cat(added)
        cells = torch.floor(added / spacing).long()
        _, inverse = torch.unique(cells, dim=0, return_inverse=True)
        first = torch.full((int(inverse.max()) + 1 if len(inverse) else 0,), len(added), device=points.device)
        added = added[first.scatter_reduce(0, inverse, torch.arange(len(added), device=points.device), "amin")]
        near = torch.cat([torch.cdist(chunk, cloud).amin(1) for chunk in added.split(4096)]) if len(added) else added[:, 0]
        added = added[near > 0.6 * spacing]
        if not len(added):
            break
        cloud = torch.cat((cloud, added))
    return cloud[len(points):]


def hidden_material(corners, points, spacing=0.0025, near_m=0.01):
    """Object particles for the part that the fingers hide from every camera.

    The slab between a jaw pair is as thick as the tightest recorded gap, because
    the object still filled the gap at that moment. Observed points are kept, and
    a pair with no object next to it gets nothing.
    """
    slabs = []
    for left in range(0, corners.shape[1], 2):
        a, b = corners[:, left], corners[:, left + 1]
        gap = ((b[:, 0] - a[:, 0]) * torch.nn.functional.normalize(torch.linalg.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0], dim=-1), dim=-1)).sum(-1).abs()
        thickness = max(float(gap.min()), 2 * spacing)
        u, v = a[0, 1] - a[0, 0], a[0, 2] - a[0, 0]
        normal = torch.nn.functional.normalize(torch.linalg.cross(u, v), dim=0)
        middle = (a[0, 1] + a[0, 2] + b[0, 1] + b[0, 2]) / 4
        axis = lambda length: (torch.arange(max(1, round(length / spacing)), device=points.device) + 0.5) * spacing - max(1, round(length / spacing)) * spacing / 2
        local = torch.cartesian_prod(axis(float(u.norm())), axis(float(v.norm())), axis(thickness))
        slab = middle + local[:, :1] * u / u.norm() + local[:, 1:2] * v / v.norm() + local[:, 2:] * normal
        distance = torch.cdist(slab, points).amin(1)
        if float(distance.min()) <= near_m:
            slabs.append(slab[distance > spacing])
    return torch.cat(slabs) if slabs else points[:0]


def dense_hidden(corners, points):
    """Everything simulated but not observed: hidden grip material and in-between particles."""
    slab = hidden_material(corners, points)
    return torch.cat((slab, densify(torch.cat((points, slab)))))


def load_deform360(episode: Path, closed_opening_m: float):
    from deform360.timestamps import parse_timestamp_file, timestamp_to_microseconds

    with np.load(episode / "rollout.npz", allow_pickle=False) as data:
        points = torch.from_numpy(data["object_points"]).float().cuda()
        valid = torch.from_numpy(data["object_visibilities"] & data["object_motions_valid"]).cuda()
        controllers = torch.from_numpy(data["controller_points"]).float().cuda()
    metadata = json.loads((episode / "metadata.json").read_text())
    camera = metadata["cameras"][0]
    timeline = parse_timestamp_file(episode / camera / "aligned_timestamps.txt")
    if len(timeline) != len(points):
        first = metadata["source_start_frame"]
        timeline = timeline[first:first + len(points)]
    stamps = np.array([timestamp_to_microseconds(t) for t, _ in timeline], dtype=np.int64)
    intervals = np.diff(stamps) / 1e6
    if len(intervals) != len(points) - 1 or (intervals <= 0).any():
        raise ValueError(f"Bad timestamps in {episode}")
    grippers = load_deform360_grippers(episode, range(len(points)), expected_num_frames=len(points))
    corners = calibrated_pads(grippers, closed_opening_m).cuda()
    tracks, anchors, gaps = deform360_jaw_tracks(controllers[None], points[0][None])
    tracks, first = tracks[0], tracks[0, 0]
    start = torch.where((gaps[0] <= 0.003)[:, None], anchors[0], first)
    taxels = deform360_jaw_taxels(controllers)

    def gate(frame, current, contact):
        contact.enabled = jaw_contact_mask(taxels[frame][None], current[None], 0.003)[0].tolist()

    recorded = pad_patches(corners)
    clamped = pad_patches(corners)
    clamped.clamped = True
    labelled = pad_patches(corners)
    labelled.clamped = True
    labelled.held = torch.from_numpy(load_holds(
        metadata["source_episode"], metadata["source_start_frame"], metadata["source_end_frame"], corners.shape[1] // 2)).cuda()
    plane = (torch.tensor([0.0, DEFORM360_FLOOR_Y_M, 0.0]), torch.tensor([0.0, 1.0, 0.0]))
    return dict(points=points, valid=valid, intervals=intervals, gravity=(0.0, -9.8, 0.0), plane=plane,
                hidden=dense_hidden(corners, points[0]),
                poses=(grippers["poses_world"][:, grippers["valid_grippers"]].cuda(), corners), modes={
        "box_75mm": (as_points(tracks - first + start, BOX_HALF_WIDTH_M, CUBE, True), gate),
        "surface_friction": (recorded, None),
        "surface_clamped": (clamped, None),
        "training_labels": (labelled, None),  # uses tactile, so never report it as vision only
    })


def load_empm(sequence: Path):
    data = pickle.loads((sequence / "final_data.pkl").read_bytes())
    points = torch.as_tensor(np.asarray(data["object_points"])).float().cuda()
    valid = torch.as_tensor(np.asarray(data["object_visibilities"]) & np.asarray(data["object_motions_valid"])).cuda()
    hands = torch.as_tensor(np.asarray(data["controller_points"])).float().cuda()
    fps = json.loads((sequence / "metadata.json").read_text())["fps"]
    boxes, widths = NativeEMPMSimulator._empm_controller_boundaries(hands[None], points[0][None], [sequence.name])
    active = widths[:, 0] > 0
    spacing = torch.cdist(hands[0], hands[0]).fill_diagonal_(torch.inf).amin(1).median()
    radius = float(spacing / 2)
    plane = (torch.zeros(3), torch.tensor([0.0, 0.0, 1.0]))
    return dict(points=points, valid=valid, intervals=np.full(len(points) - 1, 1 / fps), gravity=(0.0, 0.0, -9.8),
                plane=plane, hand_radius_mm=radius * 1000, modes={
        "box_75mm": (as_points(boxes[0][:, active], BOX_HALF_WIDTH_M, CUBE, True), None),
        "surface_friction": (as_points(hands, radius, SPHERE, False), None),
        "surface_bonded": (as_points(hands, radius, SPHERE, True), None),
    })


def best_rigid(target):
    out, first = [], target[0] - target[0].mean(0)
    for points in target:
        center = points.mean(0)
        u, _, vt = torch.linalg.svd((first.T @ (points - center)).double())
        flip = torch.diag(torch.tensor([1.0, 1.0, torch.linalg.det(vt.T @ u.T).sign()], dtype=torch.double, device=target.device))
        out.append(first @ (vt.T @ flip @ u.T).T.float() + center)
    return torch.stack(out)


def ride_gripper(points, poses, corners):
    centers = (corners[0, :, 1] + corners[0, :, 2]).reshape(-1, 2, 3).mean(1) / 2
    nearest = torch.cdist(points, centers).argmin(1)
    motion = poses @ torch.linalg.inv(poses[0])
    homogeneous = torch.cat((points, torch.ones_like(points[:, :1])), 1)
    return torch.einsum("tnij,nj->tni", motion[:, nearest], homogeneous)[..., :3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deform360", type=Path, nargs="*", default=[])
    parser.add_argument("--empm", type=Path, nargs="*", default=[])
    parser.add_argument("--E-kpa", type=float, nargs="+", default=[20.0, 200.0])
    parser.add_argument("--friction", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--floor-friction", type=float, default=0.3)
    parser.add_argument("--modes", nargs="+", default=["box_75mm", "surface_friction", "surface_clamped"])
    parser.add_argument("--balance-iterations", type=int, default=0)
    parser.add_argument("--dx-mm", type=float, default=5.0)
    parser.add_argument("--closed-opening-mm", type=float, default=36.5,
                        help="Marker distance with nothing between the pads: the median over about 20 paper, "
                             "thread, film and thin-cloth objects among all released episodes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"units": "SI", "nu": 0.3, "density": 2000.0, "dx_mm": args.dx_mm, "training": False, "floor_friction": args.floor_friction,
              "closed_opening_mm": args.closed_opening_mm, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    deform360 = lambda path: load_deform360(path, args.closed_opening_mm / 1000)
    for loader, paths in ((deform360, args.deform360), (load_empm, args.empm)):
        for path in paths:
            case = loader(path)
            target, valid = case["points"], case["valid"]

            def score(prediction):
                error = (prediction - target).norm(dim=-1) * 1000
                late = len(target) * 7 // 10
                return {"mean_mm": error[1:][valid[1:]].mean().item(), "last30pct_mm": error[late:][valid[late:]].mean().item()}

            # Baselines without any simulation: the object rides rigidly on its nearest gripper,
            # and the best rigid motion chosen with the answer in hand.
            hidden = case.get("hidden", target[0, :0])
            row = {"case": "/".join(path.parts[-2:]), "frames": len(target), "points": target.shape[1],
                   "duration_s": float(np.sum(case["intervals"])), "hand_radius_mm": case.get("hand_radius_mm"),
                   "hidden_points": len(hidden), "no_motion": score(target[:1].expand_as(target)),
                   "best_rigid": score(best_rigid(target)), "runs": []}
            if "poses" in case:
                row["ride_gripper"] = score(ride_gripper(target[0], *case["poses"]))
            print(row, flush=True)
            for E in args.E_kpa:
                for mode, (patches, gate) in case["modes"].items():
                    if mode not in args.modes:
                        continue
                    for friction in (args.friction if mode == "surface_friction" else args.friction[:1]):
                        began = time.time()
                        start = target[0] if mode == "box_75mm" else torch.cat((target[0], hidden))
                        prediction, stats = rollout(start, case["intervals"], patches, E_pa=E * 1000, nu=0.3, density=2000.0,
                                                    gravity=case["gravity"], friction=friction, dx=args.dx_mm / 1000,
                                                    plane=case["plane"], plane_friction=args.floor_friction, on_frame=gate,
                                                    balance_iterations=0 if mode == "box_75mm" else args.balance_iterations)
                        prediction = prediction[:, :target.shape[1]]
                        shift = lambda x: ((x[-1] - x[0]).mean(0) * 1000).round().tolist()
                        run = {"mode": mode, "E_kPa": E, "friction": friction, **score(prediction),
                               "center_shift_mm": shift(prediction), "gt_center_shift_mm": shift(target),
                               "finite": bool(torch.isfinite(prediction).all()), "seconds": time.time() - began, **stats}
                        row["runs"].append(run)
                        print(run, flush=True)
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Compare the simulator with saved results of a trusted version, in well under a minute.

Run once with ``--save`` on the trusted code, then without it after every change:

    python scripts/joint_training/golden_check.py --deform360 ROOT [ROOT ...] --empm ROOT --golden FILE [--save]

The clips are quick ones that broke before: thin things torn at the gripper, a rope that blew up, dough that broke,
a pita that blew up. For each, every particle that was observed is compared at every frame, and the gradient of the
error with respect to E over the first frames. ``--save`` runs everything twice, because sums on the GPU are not
exactly repeatable, and stores that difference too. A change that should not alter results must stay near it.
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_scene_material import load  # noqa: E402
from joint_training.data.common import load_rollout  # noqa: E402
from joint_training.data.empm import EMPMSceneConfig, empm_scene, seen_around  # noqa: E402
from joint_training.empm_simulator import EMPMSimulatorConfig, KnownEMPMMaterial  # noqa: E402

CONFIGS = REPO / "configs/joint_training/hydra"
DEFORM360 = ("002-rope-silk/episode_1", "071-climbing-rope/episode_8", "078-fishing-line/episode_1")
EMPM = {"double_tear_pita_test": None, "double_stretch_dough_test": 30}  # frames; None for all
GRADIENT_FRAMES = 12
SAME_MM = 0.2  # mean difference up to which a result counts as unchanged
LOOSE_MM = 5.0  # what tore off flies differently every time, so no particle counts for more than this


def deform360_clip(roots, name):
    episode = next(root / name for root in roots if (root / name).exists())
    points, valid, scene = load(episode)
    return "deform360", points, valid, scene


def empm_clip(root, name):
    config = EMPMSceneConfig(**yaml.safe_load((CONFIGS / "scene/empm.yaml").read_text()))
    record, _ = load_rollout(root / name / "final_data.pkl", trusted_pickle=True, fps=30.0)
    record = {key: value for key, value in record.items() if torch.is_tensor(value)}
    cameras = np.asarray(pickle.loads((root / name / "calibrate.pkl").read_bytes()))
    scene = empm_scene(record, *seen_around(root / name, 0, cameras), config, config.hidden_hand.get(name, ()))
    valid = record["point_visibility"].bool() & record["motion_valid"].bool()
    return "empm", record["object_points_m"][None].cuda(), valid[None].cuda(), {key: value[None].cuda() for key, value in scene.items()}


def first_frames(points, valid, scene, frames):
    if not frames or frames >= points.shape[1]:
        return points, valid, scene
    cut = {"intervals_s": frames - 1, "body_rotation": frames, "body_position": frames}
    return points[:, :frames], valid[:, :frames], {key: value[:, :cut[key]] if key in cut else value for key, value in scene.items()}


def simulated(head, source, name, points, valid, scene, gradient=False):
    batch = {"dataset_name": [source], "sequence_id": [name], "scene": scene, "rollout": {
        "object_points_m": points, "controller_points_m": points[:, :, :1], "point_visibility": valid, "motion_valid": valid}}
    material = dict(head(batch))
    simulator = EMPMSimulatorConfig(max_frames=points.shape[1]).build().train(gradient)
    torch.cuda.synchronize()
    began = time.time()
    if not gradient:
        with torch.no_grad():
            out = simulator(material, batch)["object_points_m"][0]
        torch.cuda.synchronize()
        return out, time.time() - began
    log_e = material["empm_E_mpa"].log().requires_grad_()
    out = simulator({**material, "empm_E_mpa": log_e.exp()}, batch)["object_points_m"]
    ((out - points).norm(dim=-1)[valid].mean() * 1e3).backward()
    torch.cuda.synchronize()
    return log_e.grad.item(), time.time() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deform360", type=Path, nargs="+", required=True)
    parser.add_argument("--empm", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    head = KnownEMPMMaterial(EMPMSimulatorConfig(), yaml.safe_load((CONFIGS / "materials/measured_total_lagrangian.yaml").read_text()))
    golden = {} if args.save else dict(np.load(args.golden))
    clips = [(name, None, lambda name=name: deform360_clip(args.deform360, name)) for name in DEFORM360]
    clips += [(name, frames, lambda name=name: empm_clip(args.empm, name)) for name, frames in EMPM.items()]
    failed = False
    for index, (name, frames, read) in enumerate(clips):
        source, *clip = read()
        clip = first_frames(*clip, frames)
        if not index:
            simulated(head, source, name, *first_frames(*clip, 3))  # compile before anything is timed
        points, valid = clip[0][0], clip[1][0]
        late = valid.clone()
        late[:len(late) // 2] = False
        error = lambda x: (x - points).norm(dim=-1)[late].mean().item() * 1e3
        apart = lambda x, y: (x - y).norm(dim=-1).nan_to_num(nan=1e3).mul(1e3)
        out, seconds = simulated(head, source, name, *clip)
        slope, slope_seconds = simulated(head, source, name, *first_frames(*clip, GRADIENT_FRAMES), gradient=True)
        if args.save:
            again, _ = simulated(head, source, name, *clip)
            slope_again, _ = simulated(head, source, name, *first_frames(*clip, GRADIENT_FRAMES), gradient=True)
            noise, slope_noise = apart(out, again).clamp(max=LOOSE_MM).mean().item(), abs(slope - slope_again)
            golden.update({f"{name}/x": out.cpu().numpy().astype("f4"), f"{name}/numbers": np.array([seconds, slope, slope_seconds, noise, slope_noise])})
            print(f"RES {name}: error {error(out):.2f} mm, {seconds:.2f} s, dE {slope:.4g} in {slope_seconds:.2f} s | repeats differ by {noise:.4f} mm, dE by {slope_noise:.2g}", flush=True)
            continue
        kept = torch.from_numpy(golden[f"{name}/x"]).cuda()
        old_seconds, old_slope, old_slope_seconds, noise, slope_noise = golden[f"{name}/numbers"]
        difference = apart(out, kept)
        same = difference.clamp(max=LOOSE_MM).mean().item() <= max(SAME_MM, 3 * noise) and abs(slope - old_slope) <= max(0.02 * abs(old_slope), 3 * slope_noise)
        failed |= not same
        print(f"RES {'same   ' if same else 'CHANGED'} {name}: differs by {difference.mean():.3f} mm, at most {difference.max():.2f} | error {error(kept):.2f} -> {error(out):.2f} mm"
              f" | dE {old_slope:.4g} -> {slope:.4g} | {old_seconds:.2f} -> {seconds:.2f} s, with gradient {old_slope_seconds:.2f} -> {slope_seconds:.2f} s", flush=True)
    if args.save:
        args.golden.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.golden, **golden)
    sys.exit(failed)


if __name__ == "__main__":
    main()

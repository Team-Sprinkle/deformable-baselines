"""Whether the recorded points of prepared clips can be trusted, and the line that data/clips.json needs for each.

  bash run.sh check_truth.py --clips 131-animal-toy/episode_1 --prepared-in random100 --set mine

Trusted: more than 70 % of the points lie on the outline of the object in the photos of one camera (median over five
moments), and a gripper comes within 20 mm of a point at some time. download.py fetches the masks that this needs.
"""
import argparse, json

import cv2, h5py
import numpy as np

from common import ROOTS, VIDEOS, load
from joint_training.data.deform360_processed import parse_metric_camera_file
from joint_training.data.deform360_scene import recorded_times_s

CAMERA = "brics-odroid-027_cam1"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--clips", nargs="+", required=True)
parser.add_argument("--prepared-in", default="new", choices=sorted(ROOTS))
parser.add_argument("--set", default="mine", help="the name by which evaluate.py --set will find them")
args = parser.parse_args()
for name in args.clips:
    here, video = ROOTS[args.prepared_in] / name, VIDEOS / name
    touch = (video / "tactile.mp4").exists() or (here / "robot/touch.npz").exists()
    clip = dict(clip=name, prepared_in=args.prepared_in, touch=touch)
    points, _, scene = load(clip, hands="recorded")
    truth, frames, near = points[0], points.shape[1], 9.0
    for part in range(scene["body_planes"].shape[1]):
        planes = scene["body_planes"][0, part]
        if planes[0, 3] > -1:
            for t in range(0, frames, max(frames // 12, 1)):
                local = (truth[t] - scene["body_position"][0, t, part]) @ scene["body_rotation"][0, t, part]
                near = min(near, float((local @ planes[:, :3].T - planes[:, 3]).amax(1).min()))
    meta = json.loads((here / "metadata.json").read_text())
    value = parse_metric_camera_file(video / "metric_params_refined_undistorted.txt")[CAMERA]
    camera, first, shares = value["intrinsics"] @ np.linalg.inv(value["c2w"])[:3], meta["source_start_frame"], []
    with h5py.File(video / CAMERA / "mask_refined.h5") as file:
        masks = file["data"]
        whole = len(masks) > frames + first  # of the whole recording, or of the part that is used
        for t in np.linspace(0, frames - 1, 5).astype(int):
            mask = cv2.dilate((masks[min(t + first * whole, len(masks) - 1)] > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
            seen = truth[t][::5].cpu().numpy() @ camera[:, :3].T + camera[:, 3]
            pixels = (seen[:, :2] / seen[:, 2:]).astype(int)
            inside = ((pixels >= 0) & (pixels < (mask.shape[1], mask.shape[0]))).all(1)
            hit = np.zeros(len(pixels)); hit[inside] = mask[pixels[inside, 1], pixels[inside, 0]] > 0
            shares.append(hit.mean() if mask.sum() > 150 else np.nan)
    share, times = float(np.nanmedian(shares)), recorded_times_s(here, frames)
    with np.load(here / "robot/robot.npz") as robot:
        hands = robot["T_worlds"].shape[1] if robot["T_worlds"].ndim == 4 else 1
    print(f"{name}: {share:.0%} of the points on the outline, gripper within {near * 1e3:.0f} mm")
    print(json.dumps(dict(clip=name, set=args.set, prepared_in=args.prepared_in, usable=frames > 1, frames=frames, seconds=round(float(times[-1] - times[0]), 2), points=points.shape[2], hands=hands,
                          source_start_frame=first, source_end_frame=meta["source_end_frame"], markers=(here / "robot/finger_markers.npz").exists(), touch=touch, good_truth=bool(share > 0.7 and near < 0.02))), flush=True)

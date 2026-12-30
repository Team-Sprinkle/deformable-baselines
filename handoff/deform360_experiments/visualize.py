"""Draw clips over their photos: photo, recorded points, the previous MPM and TLMPM side by side, as one HTML page.

  bash run.sh visualize.py --set 21 --out page_21.html
  bash run.sh visualize.py --set 001-rope,003-cable --out page_two.html
"""
import argparse, base64, json

import cv2
import numpy as np

from common import OUT, SHARED, VIDEOS, folder, load, materials, score, select, simulate
from joint_training.data.deform360_processed import parse_metric_camera_file

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--set", default="21")
parser.add_argument("--tlmpm-materials", default="tlmpm_final.json")
parser.add_argument("--previous-materials", default="measured.yaml")
parser.add_argument("--pictures", type=int, default=20, help="moments drawn of each clip")
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
WIDE, HIGH = 360, 270
use = {"previous": materials(args.previous_materials), "tlmpm": materials(args.tlmpm_materials)}


def project(camera, places):
    seen = places @ camera[:, :3].T + camera[:, 3]
    return seen[:, :2] / seen[:, 2:], seen[:, 2]


def view(cameras, truth, pads, turns, frames, used):
    """The camera that sees the object large, whole, and not behind a hand."""
    def worth(name):
        camera, places, hidden, outside = cameras[name][0], [], [], 0.0
        for t in frames[::4]:
            pixels, depth = project(camera, truth[t][::7])
            if (depth <= 0.05).any():
                return -1.0
            outside += ((pixels < 0) | (pixels > (1280, 720))).any(1).mean()
            behind = np.zeros(len(pixels), bool)
            for part in used:
                for back in (0.0, 0.04, 0.08, 0.12, 0.16):  # the hand lies behind its pads
                    at, near = project(camera, (pads[t, part] - back * turns[t, part][:, 0])[None])
                    behind |= (np.linalg.norm(pixels - at[0], axis=1) < 30 / max(near[0], 0.1)) & (depth > near[0])
            places.append(pixels); hidden.append(behind.mean())
        places = np.concatenate(places)
        long, wide = np.linalg.svd(places - places.mean(0), compute_uv=False) / len(places) ** 0.5
        return long * (wide + 15) * (1 - np.mean(hidden)) ** 2 * (1 - outside / len(frames[::4])) ** 3
    return max(cameras, key=worth)


sections, pictures = [], {}
for clip in select(args.set):
    name = clip["clip"]
    points, valid, scene = load(clip)
    motions, errors = [points[0].cpu().numpy()], {}
    for solver in ("previous", "tlmpm"):
        motion = simulate(points, valid, scene, [use[solver].get(name, SHARED)], solver)[0]
        errors[solver] = score(motion, points, valid)["second_mm"]; motions.append(motion.cpu().numpy())
    truth, count = motions[0], points.shape[1]
    pads, turns = scene["body_position"][0].cpu().numpy(), scene["body_rotation"][0].cpu().numpy()
    half = scene["body_pad"][0].cpu().numpy() if "body_pad" in scene else np.tile([0.032, 0.0125, 1.0], (pads.shape[1], 1))
    used = [part for part in range(pads.shape[1]) if np.abs(pads[:, part] - pads[:1, part]).sum() > 0]
    frames = np.linspace(0, count - 1, args.pictures).round().astype(int).tolist()
    cameras = {}
    for place in (folder(clip), VIDEOS / name):
        file = place / "metric_params_refined_undistorted.txt"
        for camera, value in parse_metric_camera_file(file).items() if file.exists() else ():
            if (place / camera / "undistorted.mp4").exists():
                cameras[camera] = value["intrinsics"] @ np.linalg.inv(value["c2w"])[:3], place / camera / "undistorted.mp4"
    camera, video = cameras[view(cameras, truth, pads, turns, frames, used)]
    first, capture, photos = clip["source_start_frame"], cv2.VideoCapture(str(video)), {}
    for index in range(first + count):
        if not capture.grab():
            break
        if index - first in frames:
            photos[index - first] = capture.retrieve()[1]
    pixels = np.concatenate([project(camera, truth[t])[0] for t in frames] + [project(camera, pads[t][used])[0] for t in frames])
    low, high = np.percentile(pixels, 0.5, axis=0) - 45, np.percentile(pixels, 99.5, axis=0) + 45
    wide = min(max(high[0] - low[0], (high[1] - low[1]) * WIDE / HIGH), 1280, 720 * WIDE / HIGH)
    left = int(np.clip((low[0] + high[0] - wide) / 2, 0, 1280 - wide)); top = int(np.clip((low[1] + high[1] - wide * HIGH / WIDE) / 2, 0, 720 - wide * HIGH / WIDE))
    along = truth[0] - truth[0].mean(0); along = along @ np.linalg.svd(along, full_matrices=False)[2][0]
    colour = cv2.applyColorMap((along.argsort().argsort() * 255 // len(along)).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    every, strip = max(len(along) // 2500, 1), []
    for t in frames:
        photo = photos.get(t, photos[max(photos)])
        photo = cv2.resize(photo[top:int(top + wide * HIGH / WIDE), left:int(left + wide)], (WIDE, HIGH), interpolation=cv2.INTER_AREA)
        row = [photo]
        for motion in motions:
            canvas = (photo * 0.55).astype(np.uint8)
            for (u, w), c in zip((project(camera, motion[t][::every])[0] - (left, top)) * WIDE / wide, colour[::every]):
                if 0 <= u < WIDE and 0 <= w < HIGH:
                    cv2.circle(canvas, (int(u), int(w)), 1, tuple(int(x) for x in c), -1, cv2.LINE_AA)
            for part in used:
                corners = np.c_[np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * half[part, :2], np.zeros(4)] @ turns[t, part].T + pads[t, part]
                cv2.polylines(canvas, [((project(camera, corners)[0] - (left, top)) * WIDE / wide).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
            row.append(canvas)
        strip.append("data:image/webp;base64," + base64.b64encode(cv2.imencode(".webp", np.hstack(row), [cv2.IMWRITE_WEBP_QUALITY, 68])[1]).decode())
    pictures[name] = strip
    sections.append((errors["tlmpm"] - errors["previous"], f'<h2>{name}</h2><p>previous MPM {errors["previous"]:.1f} mm, TLMPM {errors["tlmpm"]:.1f} mm</p><img data-n="{name}" alt="{name}">'))
    print(name, errors, flush=True)
page = """<!doctype html><meta charset=utf-8><title>Deform360 clips</title><style>body{font:16px system-ui;max-width:1440px;margin:auto;padding:16px 16px 80px}img{width:100%}
.bar{position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:1px solid #ccc;padding:12px;display:flex;gap:12px}input{flex:1}</style>
<h1>Photo, recorded points, previous MPM, TLMPM</h1><p>Mean error of the second half. Equal colours are the same place of the object. White: the pads.</p>""" + "".join(text for _, text in sorted(sections)) + \
    "<div class=bar><button id=p>play or stop</button><input id=s type=range min=0 max=" + str(args.pictures - 1) + " value=0></div><script>const D=" + json.dumps(pictures) + \
    ";const I=[...document.querySelectorAll('img')],s=document.getElementById('s');let on=true;const show=()=>I.forEach(i=>i.src=D[i.dataset.n][s.value]);document.getElementById('p').onclick=()=>on=!on;s.oninput=()=>{on=false;show()};setInterval(()=>{if(on){s.value=(+s.value+1)%" + str(args.pictures) + ";show()}},250);show()</script>"
(OUT / args.out).write_text(page)

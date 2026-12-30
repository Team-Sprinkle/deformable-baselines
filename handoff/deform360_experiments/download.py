"""Fetch clips of the public dataset brownu/deform360_processed (Hugging Face). Runs on the server itself, not in Docker.

  python3 download.py --root /home/ubuntu/data/deformable-baselines/deform360_index --clips 001-rope/episode_4 006-fur/episode_3
  python3 download.py --root ... --pick-100          # writes random100.json as it was drawn, and downloads nothing

A clip needs about 1 GB on the way (cameras.tar), and 60 to 500 MB in the end. What is already there is kept.
"""
import argparse, json, random, re, shutil, tarfile, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "e92deaf7e437e7e51ad464706ae647f522a279d9"
SITE = "https://huggingface.co"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--clips", nargs="*", default=[])
parser.add_argument("--pick-100", action="store_true")
args = parser.parse_args()
open_url = lambda url: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=120)

index = args.root / "files.json"  # path and size of every file of the dataset
if not index.exists():
    url, files = f"{SITE}/api/datasets/brownu/deform360_processed/tree/{REVISION}?recursive=true&expand=false&limit=1000", []
    while url:
        with open_url(url) as reply:
            files += json.load(reply)
            following = re.search(r'<([^>]+)>; rel="next"', reply.headers.get("Link") or "")
        url = following[1] if following else None
        assert url is None or url.startswith(SITE + "/")
    args.root.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps([{"path": f["path"], "size": f.get("size", 0)} for f in files if f["type"] == "file"]))
SIZE = {f["path"]: f["size"] for f in json.loads(index.read_text())}

if args.pick_100:
    # Clips used before are left out: those of selected24.json, fresh12.json and deform360_prepared_1pct.
    every = sorted({m[1] for path in SIZE if (m := re.match(r"processed/([^/]+/episode_\d+)/pcd_clean.tar", path))})
    used = {row["k"] for name in ("selected24.json", "fresh12.json") for row in json.loads((args.root / name).read_text())}
    used |= {"/".join(p.parts[-2:]) for p in (args.root.parent / "deform360_prepared_1pct/processed").glob("*/episode_*")}
    random.seed(100)
    picked = sorted(random.sample([clip for clip in every if clip not in used], 100))
    old = args.root / "random100.json"
    if old.exists():
        print("same as random100.json:", json.loads(old.read_text()) == picked)
    else:
        old.write_text(json.dumps(picked))


def fetch(path):
    place = args.root / "files" / path
    place.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(7):
        if place.exists() and place.stat().st_size == SIZE[path]:
            return True
        try:
            part = place.with_suffix(".part")
            with open_url(f"{SITE}/datasets/brownu/deform360_processed/resolve/{REVISION}/{path}") as reply, open(part, "wb") as out:
                shutil.copyfileobj(reply, out, 1 << 20)
            part.rename(place)
        except urllib.error.HTTPError as error:
            time.sleep(int(error.headers.get("Retry-After") or 3 * 2**attempt))
        except OSError:
            time.sleep(3 * 2**attempt)
    return False


def clip(name):
    here, folder = f"processed/{name}", args.root / "files/processed" / name
    for file in ("metadata.json", "robot/robot.npy", "pcd_clean.tar", "metric_params_refined_undistorted.txt", "tactile.mp4"):
        if f"{here}/{file}" not in SIZE:
            print(name, "has no", file, flush=True)
        elif not fetch(f"{here}/{file}"):
            return f"{name} FAILED at {file}"
    if len(list(folder.glob("*/undistorted.mp4"))) < 20 or not (folder / "aligned_timestamps.txt").exists():
        if not fetch(f"{here}/cameras.tar"):
            return f"{name} FAILED at cameras.tar"
        with tarfile.open(folder / "cameras.tar") as archive:
            for member in archive:  # only these files, and only to these names
                video = re.search(r"(brics-odroid-\d+_cam\d+)/undistorted\.mp4$", member.name)
                mask = re.search(r"(brics-odroid-027_cam1)/mask_refined\.h5$", member.name)  # one view is enough to check the points
                clock = member.name.endswith("aligned_timestamps.txt") and not (folder / "aligned_timestamps.txt").exists()
                if member.isfile() and (video or mask or clock):
                    out = folder / video[1] / "undistorted.mp4" if video else folder / mask[1] / "mask_refined.h5" if mask else folder / "aligned_timestamps.txt"
                    out.parent.mkdir(exist_ok=True)
                    with archive.extractfile(member) as source, open(out, "wb") as target:
                        shutil.copyfileobj(source, target, 1 << 20)
        (folder / "cameras.tar").unlink()
    return f"{name} ok, {len(list(folder.glob('*/undistorted.mp4')))} cameras"


with ThreadPoolExecutor(4) as pool:
    for line in pool.map(clip, args.clips):
        print(line, flush=True)

"""Simulate clips one by one and write their errors.

  bash run.sh evaluate.py --set 21  --solver tlmpm    --materials tlmpm_final.json --out tlmpm_21.json
  bash run.sh evaluate.py --set 21  --solver previous --materials measured.yaml    --out previous_21.json
  bash run.sh evaluate.py --set 100 --solver tlmpm    --materials shared           --out tlmpm_100.json
"""
import argparse, json, statistics, time

from common import OUT, SHARED, load, materials, score, select, simulate

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--set", default="21", help="21, 100, or the start of clip names, separated by commas")
parser.add_argument("--solver", choices=("tlmpm", "previous"), default="tlmpm")
parser.add_argument("--materials", default="tlmpm_final.json")
parser.add_argument("--hands", choices=("markers", "recorded"), default="markers")
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
known, rows = materials(args.materials), []
for clip in select(args.set):
    try:
        points, valid, scene = load(clip, args.hands)
        material = known.get(clip["clip"], SHARED)
        truth, ok, half = points[0], valid[0].bool(), points.shape[1] // 2
        still = float(((truth[:1] - truth).norm(dim=-1)[half:][ok[half:]]).mean()) * 1e3
        for _ in range(args.repeat):
            start = time.time()
            result = score(simulate(points, valid, scene, [material], args.solver)[0], points, valid)
            rows.append(dict(clip=clip["clip"], set=clip["set"], good_truth=clip["good_truth"], frames=points.shape[1], still_mm=round(still, 2), seconds=round(time.time() - start, 1), **result))
            print(json.dumps(rows[-1]), flush=True)
    except Exception as error:
        rows.append(dict(clip=clip["clip"], error=f"{type(error).__name__}: {str(error)[-160:]}"))
        print(json.dumps(rows[-1]), flush=True)
    (OUT / args.out).write_text(json.dumps(dict(settings=vars(args), rows=rows), indent=1))
for name, part in (("all", [r for r in rows if "second_mm" in r]), ("with a truth to trust", [r for r in rows if r.get("good_truth")])):
    if part:
        errors = [r["second_mm"] for r in part]
        print(f"{name}: {len(part)} runs, second half mean {statistics.mean(errors):.2f} median {statistics.median(errors):.2f} mm, blew up {sum(r['blew_up'] for r in part)}")

"""The six EMPM clips with two human hands. No finger markers and no touch exist there.

  bash run.sh evaluate_empm.py --solver tlmpm    --out tlmpm_empm.json
  bash run.sh evaluate_empm.py --solver previous --out previous_empm.json
"""
import argparse, json, statistics

import yaml

from common import HERE, OUT, REPO, load_empm, score, simulate

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--solver", choices=("tlmpm", "previous"), default="tlmpm")
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
configs, rows = REPO / "configs/joint_training/hydra", []
known = json.loads((HERE / "data/tlmpm_final_empm.json").read_text()) if args.solver == "tlmpm" else yaml.safe_load((configs / "materials/measured.yaml").read_text())["empm"]
for name, material in known.items():
    points, valid, scene = load_empm(name)
    rows.append(dict(clip=name, frames=points.shape[1], points=points.shape[2], **score(simulate(points, valid, scene, [material], args.solver)[0], points, valid)))
    print(json.dumps(rows[-1]), flush=True)
    (OUT / args.out).write_text(json.dumps(dict(settings=vars(args), rows=rows), indent=1))
print(f"second half mean {statistics.mean(row['second_mm'] for row in rows):.2f} mm, blew up {sum(row['blew_up'] for row in rows)}")

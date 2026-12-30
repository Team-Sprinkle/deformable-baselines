"""Choose E, nu, table friction and kept bend of clips by their first half alone.

  bash run.sh choose_materials.py --set 001-rope/episode_4 --out rope.json     # one clip: 1 to 7 minutes
  bash run.sh choose_materials.py --set 21 --out chosen_21.json                # all: about an hour
  bash run.sh choose_materials.py --set empm --out chosen_empm.json            # the six EMPM clips: about 20 minutes

Every candidate is simulated over the first half only. The best is run again, alone and over the whole clip. It counts
only if its first half comes out the same; otherwise the next best is tried. All candidates are written down.
"""
import argparse, json, time

import yaml

from common import OUT, REPO, load, load_empm, score, select, simulate

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--set", default="21")
parser.add_argument("--solver", choices=("tlmpm", "previous"), default="tlmpm")
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
known = yaml.safe_load((REPO / "configs/joint_training/hydra/materials/measured.yaml").read_text())
empm = args.set == "empm"
density = {clip: row["density_kg_m3"] for clip, row in known["empm" if empm else "deform360"].items()}  # typical values, not weighed
report = {}
for clip in [{"clip": name} for name in known["empm"]] if empm else select(args.set):
    start, name = time.time(), clip["clip"]
    points, valid, scene = load_empm(name) if empm else load(clip)
    flows = empm and known["empm"][name]["yield_stress_pa"] is not None  # dough
    half, rho, tried = points.shape[1] // 2, density.get(name, 500.0), []

    def run(rows):  # E / density in m2/s2, nu, table friction, kept bend, yield stress, viscosity
        rows = [row if len(row) == 6 else (*row, None, None) for row in rows]
        rows = [row for row in rows if row not in [t["row"] for t in tried]]
        if rows:
            motions = simulate(points, valid, scene, [material(row) for row in rows], args.solver, frames=half)
            tried.extend(dict(row=row, **score(motion, points, valid)) for row, motion in zip(rows, motions))

    def material(row):
        return dict(E_mpa=min(max(row[0] * rho / 1e6, 1e-3), 40.0), nu=row[1], density_kg_m3=rho, yield_stress_pa=row[4], viscosity_pa_s=row[5], table_friction=row[2], kept_bend=row[3])

    good = lambda: sorted((t for t in tried if not t["blew_up"] and t["first_mm"] == t["first_mm"]), key=lambda t: t["first_mm"])
    stiff = name.startswith(("003-cable", "068-nylon"))
    if flows:
        for ratio in (15, 50, 150):
            run([(ratio, nu, 1.0, 1.0, limit, thick) for nu in (0.3, 0.45) for limit in (150.0, 500.0, 2000.0) for thick in (3e3, 1e4, 6e4)])
    else:
        for ratio in (3, 10, 25, 50, 100, 300, 1000, 3000, *((10000, 30000) if stiff else ())):
            run([(ratio, 0.3, friction, bend) for friction in ((0.3, 1.0) if empm else (0.1, 0.3, 1.0)) for bend in (0.0, 1.0)])
    ratio, _, *rest = good()[0]["row"]
    run([(ratio * by, nu, *rest) for by in (0.55, 1.0, 1.8) for nu in (0.01, 0.15, 0.3, 0.4, 0.45)])
    if not flows:
        ratio, nu, *_ = good()[0]["row"]
        run([(ratio, nu, friction, bend) for friction in (0.1, 0.3, 0.5, 1.0, 2.0) for bend in (0.0, 0.5, 1.0)])
    for best in good()[:6]:
        again = score(simulate(points, valid, scene, [material(best["row"])], args.solver)[0], points, valid)
        if abs(again["first_mm"] - best["first_mm"]) < max(0.5, 0.08 * best["first_mm"]) and not again["blew_up"]:
            break
        print(name, "NOT the same when run again:", best, again, flush=True)
    else:
        again = None
    report[name] = dict(material=material(best["row"]), confirmed=again is not None, recorded_first_mm=best["first_mm"], again=again, tried=tried, seconds=round(time.time() - start))
    print(json.dumps({"clip": name, **{key: value for key, value in report[name].items() if key != "tried"}}), flush=True)
    (OUT / args.out).write_text(json.dumps(report, indent=1))

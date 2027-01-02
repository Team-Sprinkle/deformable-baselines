"""Prediction of motions that were not learned, and how well each cue finds the borders. Usage: score.py FIGURE RUN.pt ..."""
import math, sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

files = sys.argv[2:]; figure = sys.argv[1]; sys.argv = sys.argv[:1]
from learn import NEAR, Runs, colours, simulate

dev = torch.device("cuda"); runs = Runs(dev); saved = {f.split("/")[-1][:-3]: torch.load(f) for f in files}


def auc(score, positive):
    """Chance that a pair across a border scores higher than one within an object; 0.5 is guessing."""
    order = torch.cat((score[positive], score[~positive])); a, b = score[positive], score[~positive]
    return float(((a[:, None] > b[None]).double() + 0.5 * (a[:, None] == b[None])).mean())


def pairs(scene):
    """Near pairs, and which of them no force holds together. Left out: pairs next to a border, which a point of the border spoils for every cue."""
    p, o = scene.points, scene.owner
    i, j = torch.triu((torch.cdist(p, p) < NEAR), 1).nonzero(as_tuple=True)
    glued = (scene.name == "blocks") & (((o[i] == 1) & (o[j] == -1)) | ((o[i] == -1) & (o[j] == 1)))
    across = (o[i] != o[j]) & ~glued
    at_border = torch.zeros(len(p), dtype=torch.bool, device=dev); at_border[i[across]] = at_border[j[across]] = True
    use = across | ~(at_border[i] | at_border[j])
    return i[use], j[use], across[use]


def told(scene):
    """The right answer in the terms of the learner."""
    o, n = scene.owner, len(scene.points); i, j, across = pairs(scene)
    weak = torch.zeros(n, dtype=torch.bool, device=dev); weak[i[across]] = weak[j[across]] = True
    return torch.where(o < 0, 5e4, scene.true_E), torch.where(o < 0, 2e6, 1e2), torch.where(weak, 30.0, 2e5)


count = len(runs.items); methods = {name: [q.exp() for q in run["kept"]] for name, run in saved.items()}
methods["start"] = [q.exp() for q in runs.start]
methods["told"] = [torch.stack([runs.pad(told(s)[k], 1e2) for s, *_ in runs.items]) for k in range(3)]
errors, last = {}, {}
with torch.no_grad():
    for t in range(4):
        pick = lambda s: s.train[0] if t == 0 else list(s.test.values())[t - 1]
        grip, way, truth = runs.moves(pick)
        for name, values in methods.items():
            x = simulate(runs.X, runs.real, *values, grip, way)
            free = torch.stack([runs.pad(s.owner >= 0, False) for s, *_ in runs.items])
            errors[name, t] = (((x - truth).norm(dim=-1) * 1e3 * free[:, None]).sum((1, 2)) / free.sum(1) / x.shape[1]).tolist()
            last[name, t] = (x[:, -1].cpu(), truth[:, -1].cpu())
for k, (s, cue, what) in enumerate(runs.items):
    names = ["learned", *s.test]
    if cue == "none" and what == "motion":
        for name in ("start", "told"): print("PREDICT", s.name, name, {n: round(errors[name, t][k], 2) for t, n in enumerate(names)}, flush=True)
    for name in saved: print("PREDICT", s.name, name, cue, what, {n: round(errors[name, t][k], 2) for t, n in enumerate(names)}, flush=True)
for s in runs.scenes:
    i, j, across = pairs(s); y = s.truth(*s.train[0]); way = y - s.points
    print("BORDERS", s.name, "motion differs", round(auc((way[:, i] - way[:, j]).norm(dim=-1).amax(0), across), 3), *[f"colour {c} {auc((colours(s, c)[i] - colours(s, c)[j]).abs(), across):.3f}" for c in ("right", "wrong")])
    for k, (scene, cue, what) in enumerate(runs.items):
        if scene is s:
            for name in saved:
                E, hold, bear = (q[k] for q in methods[name]); o = s.owner; n = len(o)
                group = {**{f"object {q}": o == q for q in range(int(o.max()) + 1)}, "table": o == -1}
                print("BORDERS", s.name, name, cue, what, "found", round(auc(-torch.minimum(bear[i], bear[j]).log(), across), 3), "| pull kPa middle at borders", round(float(torch.minimum(bear[i], bear[j])[across].median()) / 1e3, 2), "within", round(float(torch.minimum(bear[i], bear[j])[~across].median()) / 1e3, 1),
                      "| E kPa", {g: round(float(E[:n][w].median()) / 1e3, 1) for g, w in group.items()}, "hold", {g: f"{float(hold[:n][w].median()):.0e}" for g, w in group.items()}, flush=True)
main = next(iter(saved)); show = [(s, k) for k, (s, cue, what) in enumerate(runs.items) if what == "image"]
fig, ax = plt.subplots(len(show), 5, figsize=(25, 3.3 * len(show)))
for r, (s, k) in enumerate(show):
    n = len(s.points); p = s.points.cpu() * 1e3; cue = runs.items[k][1]
    ax[r, 0].scatter(*p.T, c=(torch.full((n,), 0.5) if cue == "none" else colours(s, cue).cpu()), cmap="tab10", s=12); ax[r, 0].set_title(f"{s.name}, colour cue {cue}")
    for c, (q, title, lo, hi) in enumerate(((2, "learned pull it bears, log10 Pa", 1.5, 5.3), (1, "learned hold in place, log10", 2, 6.3))):
        im = ax[r, 1 + c].scatter(*p.T, c=methods[main][q][k, :n].log10().cpu(), cmap="viridis", vmin=lo, vmax=hi, s=14); ax[r, 1 + c].set_title(title); fig.colorbar(im, ax=ax[r, 1 + c])
    for c, t in enumerate((0, 3)):
        x, y = last[main, t]; a = ax[r, 3 + c]; a.scatter(*(y[k, :n] * 1e3).T, c="0.75", s=26); a.scatter(*(x[k, :n] * 1e3).T, c="tab:red", s=6)
        a.set_title(("learned motion" if t == 0 else "never seen: " + list(s.test)[2]) + f"  {errors[main, t][k]:.1f} mm")
    for a in ax[r]: a.set_aspect("equal"); a.set_xlim(-10, 215); a.set_ylim(15, 150)
fig.tight_layout(); fig.savefig(figure, dpi=55)
print("DONE")

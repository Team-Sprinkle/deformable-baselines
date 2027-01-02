"""What segment_fields.py learned: motions never seen, objects, and the bonds between them. Usage: score_fields.py FIGURE RUN.pt ...

A run has to be scored with the fields.py that it learned with."""
import sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

figure, files = sys.argv[1], sys.argv[2:]
from fields import simulate
from learn import NEAR, Runs
from segment_fields import set_motions, together, values

K = 5  # objects of "told" and "start"; what was learned brings its own number

saved = {f.split("/")[-1][:-3]: torch.load(f) for f in files}; dev = torch.device("cuda")
runs = Runs(dev, tuple(dict.fromkeys(cue for _, cue in next(iter(saved.values()))["items"]))); set_motions(runs.scenes)
assert all(run["items"] == next(iter(saved.values()))["items"] for run in saved.values()), "runs of different cues"
chosen = [k for k, i in enumerate(runs.items) if i[2] == "motion"]; runs.items = [runs.items[k] for k in chosen]
X, real = runs.X[chosen].float(), runs.real[chosen]; S = len(X)
motions = [lambda s, i=i: s.train[i] for i in range(3)] + [lambda s, i=i: list(s.test.values())[i] for i in range(3)]
free = torch.stack([runs.pad(s.owner >= 0, False) for s, *_ in runs.items])


def told():
    """The right objects, E and bonds."""
    share, E, hold, between = [], [], [], []
    for s, *_ in runs.items:
        o = s.owner + 1; share.append(runs.pad(torch.nn.functional.one_hot(o, K).double(), 1 / K)); E.append(runs.pad(torch.where(o == 0, 5e4, s.true_E), 1e4)); hold.append(runs.pad(torch.where(o == 0, 2e6, 1e2), 1e2))
        b = torch.full((K, K), 30.0, device=dev)
        if s.name == "blocks": b[0, 2] = b[2, 0] = 2e5
        between.append(b)
    E = torch.stack(E); return tuple(v.float() for v in (E, torch.stack(hold), torch.full_like(E, 2e5), torch.stack(share), torch.stack(between)))


def likeness(share):
    """Whether two points belong to one object: how alike their shares are, however many groups an object is spread over."""
    unit = share / share.norm(dim=-1, keepdim=True); return unit @ unit.mT


def cut(scene, same):
    """Share of the near pairs of two objects that are told apart, and of those within one that are by mistake."""
    i, j = torch.triu(torch.cdist(scene.points, scene.points) < NEAR, 1).nonzero(as_tuple=True)
    border, said = scene.owner[i] != scene.owner[j], same[i, j] < 0.5
    return round(float(said[border].double().mean()), 2), round(float(said[~border].double().mean()), 3)


methods = {"told": told()}
for name, run in saved.items():
    methods[name] = values(run["kept"])
    print("RUN", name, run["what"], "step", run["step"])
methods["start"] = values({k: v.float() for k, v in next(iter(saved.values()))["begin"].items()})
errors, last = {}, {}
with torch.no_grad():
    for t, motion in enumerate(motions):
        grip, way, truth = together(runs, [motion])
        for name, v in methods.items():
            x = simulate(X, real, *v, grip, way.float())
            errors[name, t] = (((x - truth).norm(dim=-1) * 1e3 * free[:, None]).sum((1, 2)) / free.sum(1) / x.shape[1]).tolist(); last[name, t] = x[:, -1].cpu(), truth[:, -1].cpu()
TOUCH = {"blocks": {"laid-table (0)": (0, -1), "GLUED-table (strong)": (1, -1)}, "cloth": {"cloth-table (0)": (0, -1)}, "box": {"box-table (0)": (0, -1), "upper-box (0)": (1, 0)}}
for k, (s, cue, _) in enumerate(runs.items):
    n, o = len(s.points), s.owner; names = list(s.test)
    for name, v in methods.items():
        if name in ("told", "start") and name == "told" and cue != "truth": continue
        E, hold, inside, share, between = (q[k] for q in v); like = likeness(share[:n])
        centre = {g: share[:n][o == g].mean(0) for g in range(-1, int(o.max()) + 1)}
        ties = {m: ("same" if like[o == a][:, o == b].median() > 0.5 else round(float(centre[a] @ between @ centre[b]) / 1e3, 2)) for m, (a, b) in TOUCH[s.name].items()}
        print("FIELDS", s.name, "|", cue, "|", name, "| learned", round(sum(errors[name, t][k] for t in range(3)) / 3, 2), "| new", {m: round(errors[name, 3 + i][k], 2) for i, m in enumerate(names)}, "| borders, false", cut(s, like),
              "| bond kPa", ties, "| E kPa", {g: round(float(E[:n][o == g].median()) / 1e3, 1) for g in centre}, "| hold", {g: f"{float(hold[:n][o == g].median()):.0e}" for g in centre}, flush=True)
first = next(iter(saved)); shown = [(s, k) for k, (s, cue, _) in enumerate(runs.items)]
fig, ax = plt.subplots(len(shown), 5, figsize=(25, 3.2 * len(shown)))
for r, (s, k) in enumerate(shown):
    n, p, v = len(s.points), s.points.cpu() * 1e3, methods[first]
    ax[r, 0].scatter(*p.T, c=saved[first]["cue"][k, :n].cpu(), cmap="tab20", vmin=0, vmax=19, s=13); ax[r, 0].set_title(f"{s.name}: cue {runs.items[k][1]}")
    ax[r, 1].scatter(*p.T, c=v[3][k, :n].argmax(-1).cpu(), cmap="tab20", vmin=0, vmax=19, s=13); ax[r, 1].set_title("learned objects, borders %s false %s" % cut(s, likeness(v[3][k, :n])))
    im = ax[r, 2].scatter(*p.T, c=v[1][k, :n].log10().cpu(), cmap="viridis", vmin=2, vmax=6.3, s=13); ax[r, 2].set_title("learned hold in place, log10"); fig.colorbar(im, ax=ax[r, 2])
    for c, t in ((3, 0), (4, 5)):
        x, y = last[first, t]; a = ax[r, c]; a.scatter(*(y[k, :n] * 1e3).T, c="0.75", s=26); a.scatter(*(x[k, :n] * 1e3).T, c="tab:red", s=6)
        a.set_title(("learned motion" if t == 0 else "never seen: " + list(s.test)[2]) + f"  {errors[first, t][k]:.1f} mm")
    for a in ax[r]: a.set_aspect("equal"); a.set_xlim(-15, 215); a.set_ylim(15, 150)
fig.tight_layout(); fig.savefig(figure, dpi=50)
print("DONE")

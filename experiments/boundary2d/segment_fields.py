"""Which object each point belongs to, what each object is like and how hard each two stick together, learned through fields.py.

Every scene shows three motions and is scored on three others. Known are the way of the grip, density, nu and friction, and
that all objects start at rest; not what is an object, what is the table, E or what is attached.
Cues for the segmentation, where its learning starts and, unless "free", what it is kept near:
  truth         the right answer: an upper bound, not a result
  wrong         colours that hide real borders and show false ones
  motion        groups of points that moved together, from their true 3D places with 1 mm of noise, also where the loss is an image
  wrong+motion  borders of either
Usage: segment_fields.py OUT STEPS motion|image SEED [K [CUES]]: the most objects that a scene may have, and only some of the cues, as "truth;wrong"
"""
import math, sys, time

import torch

from fields import simulate
from learn import NEAR, Runs, colours, picture
from scenes import FRAMES, TOP, h

given = sys.argv if sys.argv[0].endswith("segment_fields.py") else []
K = int(given[5]) if len(given) > 5 else 20
KEEP, DECIDE, UNLIKE = 0.1, 0.01, 0.3
ALIKE = 0.3  # what it costs, in the units of the fit to positions, if no point belongs with its neighbours; without it objects fall to pieces
TOGETHER = 0.0  # metres within which points learn their group together, 0 for each alone; 0.01 mends cloth, but blurs some borders
SHARP = math.log(37.0 * (K - 1))  # a point starts with 97% in the group of its cue, however many there are
MOVE = 0.1 * SHARP / math.log(37.0 * 4)  # learning rate of the groups: a point changes its group in as many steps for any K
CUES = tuple(given[6].split(";")) if len(given) > 6 else ("truth", "wrong", "wrong, free", "motion", "motion, free", "wrong+motion")
START = {"E": 2e4, "hold": 1e4, "inside": 5e4, "between": 2e3}
BOUNDS = {"E": (3e3, 1e5), "hold": (1e2, 2e6), "inside": (30.0, 2e5), "between": (10.0, 2e5)}
NOISE, APART = 0.001, 0.004


def set_motions(scenes):
    """Three motions to learn from and three others. A block may stretch by 30%: beyond, the usual MPM lets go of what is glued."""
    blocks, cloth, box = scenes; upper = TOP + h + 0.04 + h
    cloth.grips["middle"] = lambda x, y, o: (o >= 0) & (x > 0.0949) & (x < 0.1051)
    blocks.train = [("top", (0, .012)), ("top", (.012, 0)), ("top", (0, -.004))]
    blocks.test = {"higher": ("top", (0, .016)), "up and sideways": ("top", (.012, .012)), "other side": ("top", (-.015, .004))}
    cloth.train = [("left", (0, .03)), ("right", (0, .02)), ("left", (-.015, .005))]
    cloth.test = {"right higher": ("right", (0, .04)), "pull right": ("right", (.02, .01)), "MIDDLE": ("middle", (0, .03))}
    box.train = [("box", (0, .02)), ("upper", (0, .015)), ("box", (.02, 0))]
    box.test = {"box up and sideways": ("box", (.02, .02)), "upper, slanted": ("upper", (.02, .02)), "UPPER DRAGGED": ("upper", (.025, 0))}


def grouped(scene, kind):
    """Group (N,) of each point as far as a cue tells: near points belong together unless it says otherwise."""
    p, n = scene.points, len(scene.points)
    if kind == "truth": return scene.owner + 1
    same = torch.cdist(p, p) < NEAR
    if "wrong" in kind:
        c = colours(scene, "wrong"); same &= (c[:, None] - c[None]).abs() < 0.5
    if "motion" in kind:
        noise = torch.Generator(p.device).manual_seed(0)
        for motion in scene.train:
            y = scene.truth(*motion); way = y + NOISE * torch.randn(y.shape, generator=noise, device=p.device, dtype=y.dtype) - p
            way = (way[:-2] + way[1:-1] + way[2:]) / 3
            same &= (way[:, :, None] - way[:, None]).norm(dim=-1).amax(0) < APART
    label = torch.arange(n, device=p.device)
    while True:
        new = torch.where(same, label[None], n).amin(1)
        if (new == label).all(): break
        label = new
    names, label, many = label.unique(return_inverse=True, return_counts=True)
    keep = many.argsort(descending=True)[:K]; keep = keep[many[keep] >= 6]
    final = torch.full((n,), -1, device=p.device)
    for k, name in enumerate(keep.tolist()): final[label == name] = k
    while (final < 0).any():
        known = final >= 0; final[~known] = final[known][torch.cdist(p[~known], p[known]).argmin(1)]
    return final


def values(w):
    share = w["who"].softmax(-1)
    held = {n: w[n].clamp(*map(math.log, BOUNDS[n])) for n in BOUNDS}
    of = lambda v: (share * v[:, None]).sum(-1)
    lo, hi = map(math.log, BOUNDS["E"])
    return (of(held["E"]) + w["more_E"]).clamp(lo, hi).exp(), of(held["hold"]).exp(), of(held["inside"]).exp(), share, ((held["between"] + held["between"].mT) / 2).exp()


def together(runs, motions):
    """The given motions of all items one after the other: held points, ways, truths (M * S, ...)."""
    return tuple(torch.cat(v) for v in zip(*(runs.moves(m) for m in motions)))


if __name__ == "__main__":
    out, steps, what = sys.argv[1], int(sys.argv[2]), sys.argv[3]; dev = torch.device("cuda"); torch.manual_seed(int(sys.argv[4]))
    runs = Runs(dev, CUES); set_motions(runs.scenes); runs.items = [i for i in runs.items if i[2] == what]
    chosen = [k for k in range(3 * len(CUES) * 2) if k % 2 == (what == "image")]
    f = lambda v: v.float(); X, real = f(runs.X[chosen]), runs.real[chosen]; S, N = X.shape[:2]; M = 3
    who = torch.stack([runs.pad(grouped(s, cue.split(",")[0]), 0) for s, cue, _ in runs.items])
    for (s, cue, _), g in zip(runs.items, who): print("CUE", s.name, cue, g[:len(s.points)].unique(return_counts=True)[1].tolist(), flush=True)
    one = torch.nn.functional.one_hot(who, K).float()
    # Groups that no cue uses must differ from each other, or points could only move to all of them at once.
    # All cues of a scene start from the same draw, and so do the first places whatever K is.
    which = torch.tensor([runs.scenes.index(s) for s, *_ in runs.items], device=dev)
    def draw(*shape):
        most = UNLIKE * torch.randn(len(runs.scenes), *(max(n, 20) if n == K else n for n in shape), device=dev)[which]
        return most[(..., *(slice(n) for n in shape))]
    w = {"who": SHARP * one + draw(1, K) * (1 - one), "more_E": torch.zeros(S, N, device=dev)}
    for name in ("E", "hold", "inside"): w[name] = math.log(START[name]) + draw(K)
    w["between"] = math.log(START["between"]) + draw(K, K)
    begin = {k: v.clone() for k, v in w.items()}; w = {k: v.float().clone().requires_grad_() for k, v in w.items()}
    first = w["who"].detach().clone()
    if TOGETHER:
        spread = torch.exp(-(torch.cdist(X, X) / TOGETHER) ** 2) * real[:, None] * real[..., None]; spread = spread / spread.sum(-1, keepdim=True).clamp_min(1e-9)
        w["who"] = torch.zeros_like(first).requires_grad_()
    def seen(w): return {**w, "who": first + spread @ w["who"]} if TOGETHER else w
    raw = w
    opt = torch.optim.Adam([{"params": [w[n]], "lr": lr} for n, lr in (("who", MOVE), ("more_E", 0.02), ("E", 0.05), ("hold", 0.25), ("inside", 0.25), ("between", 0.25))])
    learn = together(runs, [lambda s, i=i: s.train[i] for i in range(M)]); many = lambda v: v.repeat(M, *[1] * (v.ndim - 1))
    grip, way, truth = learn[0], f(learn[1]), f(learn[2]); goal = picture(truth, many(real)) if what == "image" else None
    def play(w, grip, way, count=M):
        E, hold, inside, share, between = (v.repeat(count, *[1] * (v.ndim - 1)) for v in values(w))
        return simulate(X.repeat(count, 1, 1), real.repeat(count, 1), E, hold, inside, share, between, grip, way)
    keep = torch.tensor([0.0 if "free" in cue else KEEP for _, cue, _ in runs.items], device=dev); count = real.sum(1)
    near = (torch.cdist(X, X) < NEAR) & real[:, None] & real[..., None] & ~torch.eye(N, dtype=torch.bool, device=dev)
    best, t0, kept = torch.full((S,), torch.inf, device=dev), time.time(), None
    for i in range(steps + 1):
        w = seen(raw)
        x = play(w, grip, way)
        fit = ((x - truth).mul(1e3).square().sum(-1) * many(real)[:, None]).sum((1, 2)) / (2 * FRAMES * many(count)) if what == "motion" else (picture(x, many(real)) - goal).square().mean((1, 2)) * 1e3
        fit = fit.view(M, S).mean(0); p = w["who"].softmax(-1)
        mean = lambda v: (v * real).sum(1) / count
        stay = mean(torch.nn.functional.cross_entropy(w["who"].flatten(0, 1), who.flatten(), reduction="none").view(S, N))
        unit = p / p.norm(dim=-1, keepdim=True); torn = ((1 - unit @ unit.mT) * near).sum((1, 2)) / near.sum((1, 2))
        loss = fit + keep * stay + ALIKE * torn + DECIDE * mean(-(p * (p + 1e-9).log()).sum(-1)) + 0.1 * mean(w["more_E"].square())
        better = fit.detach() < best; best = torch.where(better, fit.detach(), best)
        kept = {k: torch.where(better.view(-1, *[1] * (v.ndim - 1)), v.detach(), v.detach() if kept is None else kept[k]) for k, v in w.items()}
        if i % 10 == 0 or i == steps:
            print(i, "s", round(time.time() - t0), "GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), " ".join(f"{s.name}/{cue}:{float(l):.3f}" for (s, cue, _), l in zip(runs.items, fit)), flush=True)
            torch.save({"kept": kept, "begin": begin, "cue": who, "best": best, "step": i, "what": what, "items": [(s.name, cue) for s, cue, _ in runs.items]}, out)
        if i == steps: break
        opt.zero_grad(); loss.sum().backward()
        for name, q in raw.items():
            flat = q.grad.view(S, -1); bad = ~torch.isfinite(flat).all(1)
            if bad.any(): print("BAD gradient", i, name, bad.nonzero()[:, 0].tolist(), flush=True); flat[bad] = 0
            flat *= (5.0 / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        opt.step()

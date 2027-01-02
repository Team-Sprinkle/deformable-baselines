"""With the right answer given: how near is the solver of fields.py to the finite elements, in both precisions, and does its gradient agree with differences?"""
import math, time

import torch

from fields import simulate
from learn import Runs

dev = torch.device("cuda"); runs = Runs(dev, ("right",)); pick = [k for k, (*_, what) in enumerate(runs.items) if what == "motion"]; K = 4
share, E, hold, between = [], [], [], []
for k in pick:
    s = runs.items[k][0]; o = s.owner + 1
    share.append(runs.pad(torch.nn.functional.one_hot(o, K).double(), 0.25)); E.append(runs.pad(torch.where(o == 0, 5e4, s.true_E), 1e4)); hold.append(runs.pad(torch.where(o == 0, 2e6, 1e2), 1e2))
    b = torch.full((K, K), 30.0, device=dev)
    if s.name == "blocks": b[0, 2] = b[2, 0] = 2e5
    between.append(b)
share, E, hold, between = map(torch.stack, (share, E, hold, between)); bear = torch.full_like(E, 2e5); X, real = runs.X[pick], runs.real[pick]
motions = [lambda s: s.train[0]] + [lambda s, i=i: list(s.test.values())[i] for i in range(3)]
for t, motion in enumerate(motions):
    grip, way, truth = (v[pick] for v in runs.moves(motion))
    for kind in ((torch.float64, torch.float32) if t == 0 else (torch.float32,)):
        c = lambda v: v.to(kind); at = time.time()
        with torch.no_grad(): x = simulate(c(X), real, c(E), c(hold), c(bear), c(share), c(between), grip, c(way)).double(); torch.cuda.synchronize()
        for j, k in enumerate(pick):
            s = runs.items[k][0]; n = len(s.points); e = (x[j, :, :n] - truth[j, :, :n]).norm(dim=-1).mean(0) * 1e3
            print(s.name, "motion", t, kind, "error mm by object", {i: round(float(e[s.owner == i].mean()), 2) for i in range(-1, int(s.owner.max()) + 1)}, "s", round(time.time() - at, 1), flush=True)
grip, way, truth = (v[pick] for v in runs.moves(motions[0])); f = lambda v: v.float()
logs = {"E": f(E.log()), "hold": f(hold.log()), "between": torch.full_like(f(between), math.log(2e3)), "logit": 3 * f(share)}
def loss(l):
    x = simulate(f(X), real, l["E"].exp(), l["hold"].exp(), f(bear), l["logit"].softmax(-1), l["between"].exp(), grip, f(way))
    return ((x - f(truth)) * 1e3).square().sum(-1).mul(real[:, None]).sum((1, 2)).double() / 1e3
leaf = {k: v.clone().requires_grad_() for k, v in logs.items()}; at = time.time(); loss(leaf).sum().backward(); print("backward s", round(time.time() - at, 1), "GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
for name in logs:
    grad = leaf[name].grad.flatten(1); unit = grad / grad.norm(dim=1, keepdim=True).clamp_min(1e-20); size = 0.02 * grad.shape[1] ** 0.5 / 4
    with torch.no_grad(): ends = [loss({**logs, name: logs[name] + sign * size * unit.view_as(logs[name])}) for sign in (1, -1)]
    print("SLOPE", name, [round(float(v), 3) for v in grad.norm(dim=1)], "differences", [round(float(v), 3) for v in (ends[0] - ends[1]) / (2 * size)], flush=True)

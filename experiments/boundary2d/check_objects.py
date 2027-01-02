"""Many possible objects in fields.py: does letting those that move alike share a field change motion or gradients, and what does it cost?

``here=K`` gives every object its own field and works out every pair.
"""
import math, time

import torch

from fields import simulate
from learn import Runs
from segment_fields import set_motions, together

dev = torch.device("cuda"); runs = Runs(dev, ("truth",)); set_motions(runs.scenes)
pick = [k for k, (*_, what) in enumerate(runs.items) if what == "motion"]; runs.items = [runs.items[k] for k in pick]; X, real = runs.X[pick].float(), runs.real[pick]
motions = [lambda s, i=i: s.train[i] for i in range(3)] + [lambda s, i=i: list(s.test.values())[i] for i in range(3)]
grip, way, truth = together(runs, motions); way, truth = way.float(), truth.float(); M = len(motions); many = lambda v: v.repeat(M, *[1] * (v.ndim - 1))
free = many(torch.stack([runs.pad(s.owner >= 0, False) for s, *_ in runs.items]))


def told(K, spread=None):
    """The right answer with room for K objects. ``spread`` puts that object evenly over all the unused places too."""
    out = []
    for s, *_ in runs.items:
        o = s.owner + 1; used = int(o.max()) + 1; share = torch.nn.functional.one_hot(o, K).double(); bond = torch.full((K, K), 30.0, device=dev)
        place = torch.arange(K, device=dev)  # which object a place belongs to
        if spread is not None:
            obj = used - 1 if spread == "last" else 0; place = torch.where(place < used, place, obj)
            share = (place[None] == o[:, None]).double(); share = share / share.sum(1, keepdim=True)
        if s.name == "blocks":
            a, b = place == 0, place == 2
            if spread is None: a, b = torch.arange(K, device=dev) == 0, torch.arange(K, device=dev) == 2
            bond[a[:, None] & b[None] | b[:, None] & a[None]] = 2e5
        out.append((runs.pad(torch.where(o == 0, 5e4, s.true_E), 1e4), runs.pad(torch.where(o == 0, 2e6, 1e2), 1e2), runs.pad(share, 1 / K), bond))
    E, hold, share, bond = (torch.stack(v).float() for v in zip(*out)); return E, hold, torch.full_like(E, 2e5), share, bond


def play(v, **how): return simulate(many(X), many(real), *(many(q) for q in v), grip, way, **how)
def wrong(x): e = ((x - truth).norm(dim=-1) * 1e3 * free[:, None]).sum((1, 2)) / free.sum(1) / x.shape[1]; return [round(float(q), 3) for q in e.view(M, 3).mean(0)]
def apart(x, y): d = (x - y).norm(dim=-1) * 1e3 * many(real)[:, None]; return "most mm " + str([round(float(q), 3) for q in d.view(M, 3, -1).amax((0, 2))]) + " mean " + str([round(float(q), 4) for q in (d.sum((1, 2)) / real.sum(1).repeat(M) / x.shape[1]).view(M, 3).mean(0)])


with torch.no_grad():
    five = play(told(5)); print("TOLD K=5 error mm (blocks, cloth, box)", wrong(five))
    print("TOLD K=5 five fields, against every pair:", apart(five, play(told(5), here=99)))
    twenty = play(told(20)); print("TOLD K=20 error mm", wrong(twenty), "against K=5:", apart(twenty, five))
    print("K=20 with every pair, against K=5:", apart(play(told(20), here=99), five))
    for which in ("last", "table"):
        for K in (8, 20):
            v = told(K, which); x = play(v); print(f"SPREAD {which} over {K - 3} or {K - 2} places: error", wrong(x), "against one place:", apart(x, five))
            if K == 20: print("   the same with every pair:", apart(play(v, here=99), five))

# A half-learned state: unsure shares and different bonds
draw = torch.Generator(dev).manual_seed(0)
def state(K, sure):
    E, hold, inside, share, bond = told(K); noise = lambda *s: torch.randn(*s, generator=draw, device=dev).float()
    return {"E": E.log(), "hold": hold.clamp_max(1e5).log(), "logit": (math.log(37.0 * (K - 1)) * sure) * share + 0.3 * noise(*share.shape), "between": math.log(2e3) + 0.5 * noise(*bond.shape)}
def unpack(l): return l["E"].exp(), l["hold"].exp(), torch.full_like(l["E"], 5e4), l["logit"].softmax(-1), ((l["between"] + l["between"].mT) / 2).exp()
def loss(l, **how): x = play(unpack(l), **how); return ((x - truth) * 1e3).square().sum(-1).mul(many(real)[:, None]).sum((1, 2)).double().view(M, 3).sum(0) / 1e4
def grads(l, **how):
    leaf = {k: v.clone().requires_grad_() for k, v in l.items()}; torch.cuda.reset_peak_memory_stats(); at = time.time(); loss(leaf, **how).sum().backward(); torch.cuda.synchronize()
    return {k: v.grad.flatten(1) for k, v in leaf.items()}, round(time.time() - at, 1), round(torch.cuda.max_memory_allocated() / 1e9, 2)
for sure in (1.0, 0.5):
    for K in (5, 20):
        l = state(K, sure); part, s1, m1 = grads(l); every, s2, m2 = grads(l, here=99)
        with torch.no_grad(): print(f"UNSURE {sure} K={K} own place has {float(l['logit'].softmax(-1)[:, 0].amax()):.2f}: motion against every pair", apart(play(unpack(l)), play(unpack(l), here=99)))
        print("   seconds and GB for a step: five fields", s1, m1, "every pair", s2, m2)
        for name in part:
            a, b = part[name], every[name]
            print("   gradient", name, "likeness to every pair", [round(float(v), 4) for v in torch.nn.functional.cosine_similarity(a, b)], "size", [round(float(v), 3) for v in a.norm(dim=1) / b.norm(dim=1)], end=" ")
            if name == "logit":
                used = l["logit"].new_tensor([3, 2, 3]); K_ = l["logit"].shape[-1]; empty = [(a[i].view(-1, K_)[:, int(u):].norm(), b[i].view(-1, K_)[:, int(u):].norm(), torch.nn.functional.cosine_similarity(a[i].view(-1, K_)[:, int(u):].flatten(), b[i].view(-1, K_)[:, int(u):].flatten(), 0)) for i, u in enumerate(used)]
                print("| of empty places: size", [round(float(p / q), 3) for p, q, _ in empty], "likeness", [round(float(c), 4) for *_, c in empty], end=" ")
            unit = a / a.norm(dim=1, keepdim=True); size = 0.01 * a.shape[1] ** 0.5 / 4
            with torch.no_grad(): ends = [loss({**l, name: l[name] + sign * size * unit.view_as(l[name])}) for sign in (1, -1)]
            print("| against differences", [round(float(p / ((q - r) / (2 * size))), 3) for p, q, r in zip(a.norm(dim=1), *ends)], flush=True)
print("DONE")

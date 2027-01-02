"""Every point, table or object, learns E, how firmly it is held in place and how much pull it bears, through a usual 2D MPM.

Nothing says what belongs together. A colour cue, right or wrong, only sets where the learning of the pull starts.
All runs go through the GPU together. Usage: learn.py OUT STEPS [E hold bear], the values that all points start from.
"""
import math, sys, time

import torch
from torch.utils.checkpoint import checkpoint

from scenes import FRAMES, H, NU, RHO, TIME, colours, scenes

DX = 0.01
GX, GY, ORIGIN = 36, 24, (-0.06, -0.02)
MASS, VOL = RHO * H * H, H * H
LOW, HIGH = tuple(map(math.log, (3e3, 1e2, 30.0))), tuple(map(math.log, (1e5, 2e6, 2e5)))
START = tuple(map(float, sys.argv[3:6])) if sys.argv[0].endswith("learn.py") and len(sys.argv) > 5 else (2e4, 1e4, 1e4)
NEAR = 0.0081  # across the 2.5 mm between objects too


def simulate(X, real, E, hold, bear, grip, move):
    """X (S, N, 2), ``real`` which points exist, the three values (S, N), held points (S, N), their way (S, 2). Places (S, T, N, 2)."""
    dev, S, N = X.device, *X.shape[:2]
    c = math.sqrt(max(float(E.detach().max()), 5e4) * (1 - NU) / ((1 + NU) * (1 - 2 * NU)) / RHO)
    per = math.ceil(TIME / FRAMES / (0.3 * DX / c)); dt = TIME / FRAMES / per
    origin, I = torch.tensor(ORIGIN, device=dev), torch.eye(2, device=dev)
    off = torch.cartesian_prod(torch.arange(3), torch.arange(3)).to(dev)
    g = grip[..., None]; target = torch.where(g, move[:, None] / TIME, 0.0)
    m = torch.where(grip, 100.0, 1.0) * MASS * real
    mu, lam = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU)); soft = 0.1 * bear + 100.0
    row = (torch.arange(S, device=dev) * GX * GY)[:, None, None]
    weight_down = torch.tensor([0.0, -9.8], device=dev)

    def frame(x, v, C, F, mu, lam, bear, soft, hold):
        for _ in range(per):
            a, b = F[..., 0, 0] + F[..., 1, 1], F[..., 1, 0] - F[..., 0, 1]; n = torch.sqrt(a * a + b * b + 1e-18)
            R = torch.stack((torch.stack((a, -b), -1), torch.stack((b, a), -1)), -2) / n[..., None, None]
            J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
            tau = 2 * mu[..., None, None] * (F - R) @ F.mT + (lam * J * (J - 1))[..., None, None] * I
            mid, dif, sh = (tau[..., 0, 0] + tau[..., 1, 1]) / 2, (tau[..., 0, 0] - tau[..., 1, 1]) / 2, (tau[..., 0, 1] + tau[..., 1, 0]) / 2
            r = torch.sqrt(dif * dif + sh * sh + 1.0)
            cut = lambda p: p - soft * torch.nn.functional.softplus((p - bear) / soft)
            p1, p2 = cut(mid + r), cut(mid - r); m2, k = (p1 + p2) / 2, (p1 - p2) / 2 / r
            tau = torch.stack((torch.stack((m2 + k * dif, k * sh), -1), torch.stack((k * sh, m2 - k * dif), -1)), -2)
            q = (x - origin) / DX; base = (q.detach() - 0.5).floor(); f = q - base
            w = torch.stack((0.5 * (1.5 - f) ** 2, 0.75 - (f - 1) ** 2, 0.5 * (f - 0.5) ** 2), -2)
            W = w[..., off[:, 0], 0] * w[..., off[:, 1], 1]; d = (off - f[..., None, :]) * DX
            cell = base.long()[..., None, :] + off
            idx = (row + cell[..., 0].clamp(0, GX - 1) * GY + cell[..., 1].clamp(0, GY - 1)).reshape(-1)
            A = -dt * VOL * 4 / DX**2 * tau * real[..., None, None] + m[..., None, None] * C
            pull = dt * MASS * (weight_down - hold[..., None] * (x - X)) * (~g) * real[..., None]
            mom = W[..., None] * ((m[..., None] * v + pull)[..., None, :] + d @ A.mT)
            P = torch.zeros(S * GX * GY, 2, device=dev).index_add(0, idx, mom.reshape(-1, 2))
            M = torch.zeros(S * GX * GY, device=dev).index_add(0, idx, (W * m[..., None]).reshape(-1))
            V = (P / (M[:, None] + 1e-9))[idx].view(S, N, 9, 2)
            vp = (W[..., None] * V).sum(-2); C = 4 / DX**2 * (W[..., None] * V).mT @ d
            v = torch.where(g, target, vp); x = x + dt * v
            F = (I + dt * C) @ F
        return x, v, C, F

    state = X.clone(), target.clone(), torch.zeros(S, N, 2, 2, device=dev), I.expand(S, N, 2, 2), 
    out = []
    for _ in range(FRAMES):
        state = checkpoint(frame, *state, mu, lam, bear, soft, hold, use_reentrant=False) if torch.is_grad_enabled() else frame(*state, mu, lam, bear, soft, hold)
        out.append(state[0])
    return torch.stack(out, 1)


ACROSS, UP = torch.arange(0.0, 0.2, 0.005), torch.arange(0.015, 0.15, 0.005)


def picture(x, real, s=0.004):
    """Outline of everything, without colour, so that the cue cannot come in this way. x (S, T, N, 2)."""
    a, b = (torch.exp(-((x[..., k, None] - line.to(x.device)) ** 2) / (2 * s * s)) for k, line in enumerate((ACROSS, UP)))
    return 1 - torch.exp(-((a * real[:, None, :, None]).mT @ b).flatten(2))


def contrast(scene, kind):
    """Greatest difference in colour to any near point, up to 1."""
    c = colours(scene, kind); near = torch.cdist(scene.points, scene.points) < NEAR
    return ((c[:, None] - c[None]).abs().clamp(max=1) * near).amax(1)


class Runs:
    """scene x cue x what is compared, in one batch with room for the largest scene."""

    def __init__(self, device, cues=("none", "right", "wrong")):
        self.scenes = scenes(device); self.N = max(len(s.points) for s in self.scenes); self.device = device
        self.items = [(s, cue, what) for s in self.scenes for cue in cues for what in ("motion", "image")]
        pad = lambda v, fill: torch.cat((v, torch.full((self.N - len(v), *v.shape[1:]), fill, dtype=v.dtype, device=device)))
        self.pad = pad
        self.X = torch.stack([pad(s.points, 0.0) for s, *_ in self.items])
        self.real = torch.stack([pad(torch.ones(len(s.points), dtype=torch.bool, device=device), False) for s, *_ in self.items])
        z = torch.tensor(START, device=device).log()[:, None, None].expand(3, len(self.items), self.N).clone()
        for i, (s, cue, _) in enumerate(self.items):
            if cue in ("right", "wrong"):
                z[2, i, :len(s.points)] -= 3.5 * contrast(s, cue)  # 10 kPa to 300 Pa, at which nothing here would hold together
        self.start = z

    def moves(self, pick):
        """Held points and ways for one motion of each scene; ``pick`` gives it."""
        grip = {s.name: self.pad(s.held(pick(s)[0], s.points, torch.where(s.owner < 0, -1, s.owner)) & (s.owner >= 0), False) for s in self.scenes}
        way = {s.name: torch.tensor(pick(s)[1], device=self.device, dtype=torch.float64) for s in self.scenes}
        truth = {s.name: self.pad(s.truth(*pick(s)).transpose(0, 1), 0.0).transpose(0, 1) for s in self.scenes}
        return tuple(torch.stack([d[s.name] for s, *_ in self.items]) for d in (grip, way, truth))


if __name__ == "__main__":
    out, steps = sys.argv[1], int(sys.argv[2]); dev = torch.device("cuda")
    runs = Runs(dev); grip, way, truth = runs.moves(lambda s: s.train[0])
    with torch.no_grad(): goal = picture(truth, runs.real)
    image = torch.tensor([what == "image" for *_, what in runs.items], device=dev)
    z = [q.clone().requires_grad_() for q in runs.start]
    opt = torch.optim.Adam([{"params": [z[0]], "lr": 0.05}, {"params": [z[1]], "lr": 0.25}, {"params": [z[2]], "lr": 0.25}])
    best, kept, t0 = torch.full((len(runs.items),), torch.inf, device=dev), [q.detach().clone() for q in z], time.time()
    for i in range(steps + 1):
        x = simulate(runs.X, runs.real, *(q.exp() for q in z), grip, way)
        by_motion = (((x - truth) * 1e3).square().sum(-1) * runs.real[:, None]).sum((1, 2)) / (2 * FRAMES * runs.real.sum(1))
        by_image = (picture(x, runs.real) - goal).square().mean((1, 2)) * 1e3
        loss = torch.where(image, by_image, by_motion)
        better = loss.detach() < best; best = torch.where(better, loss.detach(), best)
        kept = [torch.where(better[:, None], q.detach(), k) for q, k in zip(z, kept)]
        if i % 10 == 0 or i == steps:
            print(i, "s", round(time.time() - t0), "GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), " ".join(f"{s.name}/{cue}/{what[0]}:{float(l):.3f}" for (s, cue, what), l in zip(runs.items, loss)), flush=True)
            torch.save({"kept": kept, "best": best, "step": i, "items": [(s.name, cue, what) for s, cue, what in runs.items]}, out)
        if i == steps: break
        opt.zero_grad(); loss.sum().backward()
        for q in z:
            bad = ~torch.isfinite(q.grad).all(1)
            if bad.any(): print("BAD gradient", i, [runs.items[j][0].name + "/" + "/".join(runs.items[j][1:]) for j in bad.nonzero()[:, 0].tolist()], flush=True); q.grad[bad] = 0
            q.grad *= (5.0 / q.grad.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        opt.step()
        with torch.no_grad():
            for q, lo, hi in zip(z, LOW, HIGH): q.clamp_(lo, hi)

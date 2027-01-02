"""The usual 2D MPM with one velocity field for every object, and contact, friction and a bond of limited strength between them.

A point gives and takes its motion by its share of each object. Points of one object always move together, and two objects
pass each other a push, and no more pull than their bond bears. Nothing weakens an object next to a border.

There may be many more objects to choose from than meet anywhere. Every node has ``HERE`` fields. Objects that move alike
there share one, with all their mass and momentum, so that only what meets with different velocities takes a field and only
those push each other. With up to HERE objects each has its own. What is merged loses no more than how little its parts
differed in velocity, and a share of an empty object has its gradient through the field that the object is in.
"""
import math

import torch
from torch.utils.checkpoint import checkpoint

from learn import DX, GX, GY, MASS, ORIGIN, VOL
from scenes import FRAMES, FRICTION, NU, RHO, TIME

HERE = 5
ROWS = 1.13  # by how much the overlap of two fields at a flat border, added over the rows of nodes, exceeds one


def alike(sums, own):
    """Field (nodes, K) of each object, of which ``sums`` are momentum and mass, and what it has of the mass of its field (nodes, K, own).

    The first field is that of the heaviest object. Each other one starts with the object whose motion is worst met by those so far.
    """
    mass = sums[..., 2]; v = sums[..., :2] / (mass[..., None] + 1e-20); rows = torch.arange(len(v), device=v.device)
    first = mass.argmax(1); far = (v - v[rows, first][:, None]).square().sum(-1); field = torch.zeros_like(mass, dtype=torch.long)
    for k in range(1, own):
        new = (mass * far).argmax(1); d = (v - v[rows, new][:, None]).square().sum(-1); nearer = d < far
        field, far = torch.where(nearer, k, field), torch.minimum(far, d)
    of = torch.nn.functional.one_hot(field, own).to(mass.dtype) * mass[..., None]; total = of.sum(1, keepdim=True)
    even = 1 / mass.shape[1]
    return field, torch.where(total > 1e-12, of / (total + 1e-30), torch.full_like(of, even))


def simulate(X, real, E, hold, bear, share, between, grip, move, at_once=24, here=HERE):
    """X (S, N, 2); E, hold, bear (S, N); share (S, N, K) adds up to 1; between (S, K, K) in Pa. Places (S, T, N, 2)."""
    dev, kind, S, N, K = X.device, X.dtype, *share.shape
    c = math.sqrt(max(float(E.detach().max()), 5e4) * (1 - NU) / ((1 + NU) * (1 - 2 * NU)) / RHO)
    per = math.ceil(TIME / FRAMES / (0.3 * DX / c)); dt = TIME / FRAMES / per
    origin, I = torch.tensor(ORIGIN, device=dev, dtype=kind), torch.eye(2, device=dev, dtype=kind)
    off = torch.cartesian_prod(torch.arange(3), torch.arange(3)).to(dev)
    g = grip[..., None]; target = torch.where(g, move[:, None] / TIME, 0.0).to(kind)
    m = torch.where(grip, 100.0, 1.0).to(kind) * MASS * real
    down = torch.tensor([0.0, -9.8], device=dev, dtype=kind)
    row = (torch.arange(S, device=dev) * GX * GY)[:, None, None]
    own = min(here, K)  # fields at a node
    first, second = torch.triu_indices(own, own, 1, device=dev)
    tiny = 1e-9
    scene_of = torch.arange(S, device=dev).repeat_interleave(GX * GY)

    def run(x, v, C, F, E, bear, hold, share, between, count):
        mu, lam, soft = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU)), 0.1 * bear + 100.0
        cut = lambda p: p - soft * torch.nn.functional.softplus((p - bear) / soft)
        for _ in range(count):
            a, b = F[..., 0, 0] + F[..., 1, 1], F[..., 1, 0] - F[..., 0, 1]; n = torch.sqrt(a * a + b * b + 1e-12)
            R = torch.stack((torch.stack((a, -b), -1), torch.stack((b, a), -1)), -2) / n[..., None, None]
            J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
            tau = 2 * mu[..., None, None] * (F - R) @ F.mT + (lam * J * (J - 1))[..., None, None] * I
            mid, dif, sh = (tau[..., 0, 0] + tau[..., 1, 1]) / 2, (tau[..., 0, 0] - tau[..., 1, 1]) / 2, (tau[..., 0, 1] + tau[..., 1, 0]) / 2
            r = torch.sqrt(dif * dif + sh * sh + 1.0)
            p1, p2 = cut(mid + r), cut(mid - r); m2, k = (p1 + p2) / 2, (p1 - p2) / 2 / r
            tau = torch.stack((torch.stack((m2 + k * dif, k * sh), -1), torch.stack((k * sh, m2 - k * dif), -1)), -2)
            q = (x - origin) / DX; base = (q.detach() - 0.5).floor(); f = q - base
            w = torch.stack((0.5 * (1.5 - f) ** 2, 0.75 - (f - 1) ** 2, 0.5 * (f - 0.5) ** 2), -2)
            s = torch.stack((f - 1.5, 2 * (1 - f), f - 0.5), -2) / DX
            W = w[..., off[:, 0], 0] * w[..., off[:, 1], 1]; d = (off - f[..., None, :]) * DX
            slope = torch.stack((s[..., off[:, 0], 0] * w[..., off[:, 1], 1], w[..., off[:, 0], 0] * s[..., off[:, 1], 1]), -1)
            cell = base.long()[..., None, :] + off
            idx = (row + cell[..., 0].clamp(0, GX - 1) * GY + cell[..., 1].clamp(0, GY - 1)).reshape(-1)
            A = -dt * VOL * 4 / DX**2 * tau * real[..., None, None] + m[..., None, None] * C
            pull = dt * MASS * (down - hold[..., None] * (x - X)) * (~g) * real[..., None]
            mom = W[..., None] * ((m[..., None] * v + pull)[..., None, :] + d @ A.mT)  # (S, N, 9, 2)
            heavy = W * m[..., None]
            if own == K:
                mine, tie = share[:, :, None], between[scene_of]
            else:
                # The choice of fields has no gradient, what follows from it has.
                with torch.no_grad():
                    field, part = alike(torch.zeros(S * GX * GY, K, 3, device=dev, dtype=kind).index_add(
                        0, idx, (torch.cat((mom, heavy[..., None]), -1)[..., None, :] * share[:, :, None, :, None]).reshape(-1, K, 3)), own)
                mine = torch.zeros(S, N, 9, own, device=dev, dtype=kind).scatter_add(-1, field[idx].view(S, N, 9, K), share[:, :, None].expand(-1, -1, 9, -1))
                part = part.view(S, GX * GY, K, own)  # of the mass of each field, what each object has: the bonds weigh by it
                tie = (part.mT @ torch.einsum("skl,sgla->sgka", between, part)).flatten(0, 1)
            # momentum and mass of every field, and how the mass changes as its points move, which is against the slope from node to node
            send = torch.cat((mom, heavy[..., None], slope * m[..., None, None]), -1)
            nodes = torch.zeros(S * GX * GY, own, 5, device=dev, dtype=kind).index_add(0, idx, (send[..., None, :] * mine[..., None]).reshape(-1, own, 5))
            M = nodes[..., 2]; V = nodes[..., :2] / (M[..., None] + tiny)
            # By the share of all mass at the node, and the slope for each mass: an object in several fields is pushed like one in one.
            Mk, Ml, all_mass = M[:, first], M[:, second], M.sum(1, keepdim=True) + tiny; both = Mk * Ml / all_mass
            steep = nodes[..., 3:] / (M[..., None] + tiny); n = steep[:, first] - steep[:, second]; n = n / torch.sqrt(n.square().sum(-1, keepdim=True) + tiny)  # from the first to the second
            rel = V[:, first] - V[:, second]; vn = (rel * n).sum(-1); along = rel - vn[..., None] * n
            near = 4 * both / all_mass / ROWS
            bond = tie[:, first, second] * DX * dt * near + tiny
            limited = lambda value, most: most * torch.tanh(value / most)
            press = both * vn.clamp_min(0)
            normal = press - limited(both * (-vn).clamp_min(0), bond)
            size = torch.sqrt(along.square().sum(-1) + 1e-12)
            drag = limited(both * size, FRICTION * press + bond)
            give = normal[..., None] * n + (drag / size)[..., None] * along
            V = V + (torch.zeros_like(V).index_add(1, second, give) - torch.zeros_like(V).index_add(1, first, give)) / (M[..., None] + tiny)
            Vp = (V[idx].view(S, N, 9, own, 2) * mine[..., None]).sum(-2)
            vp = (W[..., None] * Vp).sum(-2); C = 4 / DX**2 * (W[..., None] * Vp).mT @ d
            v = torch.where(g, target, vp); x = x + dt * v
            F = (I + dt * C) @ F
        return x, v, C, F

    state, out = (X.clone(), target.clone(), torch.zeros(S, N, 2, 2, device=dev, dtype=kind), I.expand(S, N, 2, 2)), []
    for _ in range(FRAMES):
        for done in range(0, per, at_once):
            args = *state, E, bear, hold, share, between, min(at_once, per - done)
            state = checkpoint(run, *args, use_reentrant=False) if torch.is_grad_enabled() else run(*args)
        out.append(state[0])
    return torch.stack(out, 1)

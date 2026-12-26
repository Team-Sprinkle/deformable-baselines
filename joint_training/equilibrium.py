"""Internal stress that lets a recorded first frame carry its own weight.

A recording starts from a shape already loaded by gravity. Treated as unloaded, the
object would sag a second time. The stress is found once, by linear statics on the
simulator's own grid, so forces cancel exactly where the solver evaluates them.
Balance depends on weight and geometry, not on E, which therefore stays free to fit.
"""

from __future__ import annotations

import itertools

import torch


def _transfer(x, dx):
    """Grid nodes (N, 27, 3), weights (N, 27) and weight gradients (N, 27, 3) of the solver's splines."""
    base = (x / dx - 0.5).long()
    f = x / dx - base
    w = torch.stack((0.5 * (1.5 - f) ** 2, 0.75 - (f - 1) ** 2, 0.5 * (f - 0.5) ** 2), 1)
    d = torch.stack((f - 1.5, -2 * (f - 1), f - 0.5), 1) / dx
    offset = torch.tensor(list(itertools.product(range(3), repeat=3)), device=x.device)
    i, j, k = offset.unbind(1)
    a, b, c = w[:, i, 0], w[:, j, 1], w[:, k, 2]
    slope = torch.stack((d[:, i, 0] * b * c, a * d[:, j, 1] * c, a * b * d[:, k, 2]), -1)
    return base[:, None] + offset, a * b * c, slope


class _TwoLevel:
    """Preconditioner: 3x3 blocks, plus rigid motions of node clusters for the slow bending modes."""

    def __init__(self, blocks, neighbour, ids, owner, position, free, limit=900):
        count, device = len(blocks), blocks.device
        self.free = free
        self.inverse = torch.linalg.inv(blocks[:, 62] + 1e-12 * torch.eye(3, dtype=torch.double, device=device))
        side = 4
        while True:
            cells = torch.cat((owner[:, None], position // side), 1)
            _, cluster = torch.unique(cells, dim=0, return_inverse=True)
            clusters = int(cluster.max()) + 1
            if clusters <= limit:
                break
            side += 1
        size = torch.bincount(cluster, minlength=clusters).double()
        place = position.double()
        middle = torch.zeros(clusters, 3, dtype=torch.double, device=device).index_add_(0, cluster, place) / size[:, None]
        x, y, z = ((place - middle[cluster]) / side).unbind(1)
        o, i = torch.zeros_like(x), torch.ones_like(x)
        # Three translations and three rotations per cluster, (N, 3, 6).
        self.modes = torch.stack((torch.stack((i, o, o, o, z, -y), 1), torch.stack((o, i, o, -z, o, x), 1),
                                  torch.stack((o, o, i, y, -x, o), 1)), 1) * free[..., None]
        self.cluster, self.clusters = cluster, clusters
        padded = torch.cat((self.modes, self.modes.new_zeros(1, 3, 6)))
        other = torch.cat((cluster, cluster.new_zeros(1)))
        coarse = torch.zeros(clusters * clusters, 36, dtype=torch.double, device=device)
        for start in range(0, count, 8192):
            part = slice(start, start + 8192)
            local = torch.einsum("nia,nkij,nkjb->nkab", self.modes[part], blocks[part], padded[neighbour[part]])
            coarse.index_add_(0, (cluster[part][:, None] * clusters + other[neighbour[part]]).flatten(), local.flatten(0, 1).flatten(1))
        coarse = coarse.view(clusters, clusters, 6, 6).permute(0, 2, 1, 3).reshape(6 * clusters, 6 * clusters)
        # Fully held clusters have empty rows; the small shift leaves them at rest.
        coarse.diagonal().add_(1e-10 * coarse.diagonal().max())
        self.factor = torch.linalg.cholesky((coarse + coarse.T) / 2)

    def __call__(self, r):
        fine = torch.einsum("nij,nj->ni", self.inverse, r)
        load = torch.zeros(self.clusters, 6, dtype=torch.double, device=r.device)
        load.index_add_(0, self.cluster, torch.einsum("nia,ni->na", self.modes, r))
        rigid = torch.cholesky_solve(load.flatten()[:, None], self.factor).view(-1, 6)
        return (fine + torch.einsum("nia,na->ni", self.modes, rigid[self.cluster])) * self.free


@torch.no_grad()
def balancing_stress(x, active, volume, gravity, density, dx, shape, *, fixed, supported, normal,
                     poisson=0.3, iterations=1500, tolerance=0.01, chunk=2048):
    """Stress (B, N, 3, 3) in pascals that balances gravity at ``x`` (grid coordinates in metres).

    ``fixed`` nodes (B, X, Y, Z) hold the object. ``supported`` nodes only push along ``normal`` (B, 3).
    ``tolerance`` is the share of the weight left unbalanced. Objects held by nothing stay stress-free and fall.
    """
    scene = torch.arange(len(x), device=x.device)[:, None].expand(x.shape[:2])[active]
    points, share = x[active].double(), volume[active].double()
    nodes, weight, slope = _transfer(points, dx)
    size = torch.tensor(shape, device=x.device)
    flat = ((scene[:, None] * size[0] + nodes[..., 0]) * size[1] + nodes[..., 1]) * size[2] + nodes[..., 2]
    ids, local = torch.unique(flat, return_inverse=True)
    count = len(ids)
    owner = ids // int(size.prod())
    mass = torch.zeros(count, dtype=torch.double, device=x.device).index_add_(0, local.flatten(), (share[:, None] * weight).flatten())

    # Stiffness for unit density and E = 1. A pair of nodes is at most two cells apart, hence 125 neighbours.
    mu, lam = 1 / (2 * (1 + poisson)), poisson / ((1 + poisson) * (1 - 2 * poisson))
    blocks = torch.zeros(count * 125, 9, dtype=torch.double, device=x.device)
    offset = nodes[0] - nodes[0, :1]
    pair = offset[None] - offset[:, None] + 2
    pair = (pair[..., 0] * 25 + pair[..., 1] * 5 + pair[..., 2]).flatten()
    eye = torch.eye(3, dtype=torch.double, device=x.device)
    for start in range(0, len(points), chunk):
        g, v = slope[start:start + chunk], share[start:start + chunk]
        outer = torch.einsum("p,pai,pbj->pabij", v, g, g)
        block = lam * outer + mu * outer.transpose(-1, -2) + mu * outer.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye
        where = (local[start:start + chunk][:, :, None] * 125).expand(-1, -1, 27).flatten(1) + pair
        blocks.index_add_(0, where.flatten(), block.flatten(0, 2).flatten(1))
    blocks = blocks.view(count, 125, 3, 3)
    steps = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)), device=x.device)
    wanted = ids[:, None] + (steps[:, 0] * size[1] + steps[:, 1]) * size[2] + steps[:, 2]
    neighbour = torch.searchsorted(ids, wanted).clamp_max(count - 1)
    neighbour = torch.where(ids[neighbour] == wanted, neighbour, count)
    # A little inertia keeps unsupported bodies solvable: they accelerate without straining.
    blocks[:, 62] += 1e-3 * mass[:, None, None] * eye
    force = mass[:, None] * gravity.double()[owner]

    def apply(u):
        return torch.einsum("nkij,nkj->ni", blocks, torch.cat((u, u.new_zeros(1, 3)))[neighbour])

    position = torch.stack((ids // (size[1] * size[2]) % size[0], ids // size[2] % size[1], ids % size[2]), 1)
    always = fixed.flatten()[ids]
    support = supported.flatten()[ids] & ~always
    direction = normal.double()[owner]
    holding = support.clone()
    u = torch.zeros(count, 3, dtype=torch.double, device=x.device)
    used = 0
    for rounds in range(20):
        free = ~(always | holding)[:, None]
        u = u * free
        r = (force - apply(u)) * free
        precondition = _TwoLevel(blocks, neighbour, ids, owner, position, free.double())
        z = precondition(r)
        p, rz = z, (r * z).sum()
        goal = tolerance * (force * free).norm()
        while used < iterations and r.norm() > goal:
            q = apply(p) * free
            alpha = rz / (p * q).sum()
            u, r = u + alpha * p, r - alpha * q
            z = precondition(r)
            new = (r * z).sum()
            p, rz, used = z + new / rz * p, new, used + 1
        reaction = ((apply(u) - force) * direction).sum(-1)
        sinking = (u * direction).sum(-1) < 0
        change = support & torch.where(holding, reaction < 0, sinking)
        if not change.any() or used >= iterations:
            break
        holding = holding ^ change
    gradient = torch.einsum("pai,paj->pij", u[local], slope)
    trace = gradient.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    stress = torch.zeros((*x.shape[:2], 3, 3), device=x.device)
    stress[active] = (density * (lam * trace * eye + mu * (gradient + gradient.transpose(-1, -2)))).float()
    return stress, {"iterations": used, "residual": float(r.norm() / force.norm().clamp_min(1e-30)), "rounds": rounds + 1}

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
    """Grid nodes (N, 27, 3), weights (N, 27) and weight gradients (N, 27, 3) of the solver's splines.

    The solver itself uses 4 / dx^2 times weight and distance in place of the gradients. That leaves some motions of
    the grid almost without stiffness, in which this search would wander for a thousand steps.
    """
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
    """Preconditioner: 3x3 blocks, plus rigid motions of node clusters for the slow bending modes.

    Every scene has its own clusters and its own coarse matrix. ``free`` may change later: what was built for other
    free nodes is still a good approximation, and only that is asked of it.
    """

    def __init__(self, blocks, neighbour, middle_block, owner, position, scenes):
        count, device = len(blocks), blocks.device
        self.inverse = torch.linalg.inv(middle_block + 1e-12 * torch.eye(3, dtype=torch.double, device=device))
        limit = min(900, int((2e9 / (8 * 36 * scenes)) ** 0.5))  # clusters in a scene, for 2 GB of matrices
        side = 4
        while True:
            cells = torch.cat((owner[:, None], position // side), 1)
            names, cluster = torch.unique(cells, dim=0, return_inverse=True)
            in_scene = torch.bincount(names[:, 0], minlength=scenes)
            if int(in_scene.max()) <= limit:
                break
            side += 1
        self.most, self.scenes = int(in_scene.max()), scenes
        # Clusters are sorted by scene; number them within it, on rows of ``most``.
        rank = torch.arange(len(names), device=device) - (in_scene.cumsum(0) - in_scene)[names[:, 0]]
        cluster = (names[:, 0] * self.most + rank)[cluster]
        clusters = scenes * self.most
        size = torch.bincount(cluster, minlength=clusters).double().clamp_min(1)
        place = position.double()
        middle = torch.zeros(clusters, 3, dtype=torch.double, device=device).index_add_(0, cluster, place) / size[:, None]
        x, y, z = ((place - middle[cluster]) / side).unbind(1)
        o, i = torch.zeros_like(x), torch.ones_like(x)
        # Three translations and three rotations per cluster, (N, 3, 6).
        self.modes = torch.stack((torch.stack((i, o, o, o, z, -y), 1), torch.stack((o, i, o, -z, o, x), 1),
                                  torch.stack((o, o, i, y, -x, o), 1)), 1)
        self.cluster, self.neighbour, self.blocks = cluster, neighbour, blocks

    def build(self, free):
        """The coarse matrices for these free nodes (N, 1)."""
        modes, most, device = self.modes * free[..., None], self.most, free.device
        padded = torch.cat((modes, modes.new_zeros(1, 3, 6)))
        inside = torch.cat((self.cluster % most, self.cluster.new_zeros(1)))
        coarse = torch.zeros(self.scenes * most * most, 36, dtype=torch.double, device=device)
        for start in range(0, len(modes), 32768):
            part = slice(start, start + 32768)
            local = torch.einsum("nia,nkij,nkjb->nkab", modes[part], self.blocks[part], padded[self.neighbour[part]])
            coarse.index_add_(0, (self.cluster[part][:, None] * most + inside[self.neighbour[part]]).flatten(), local.flatten(0, 1).flatten(1))
        coarse = coarse.view(self.scenes, most, most, 6, 6).permute(0, 1, 3, 2, 4).reshape(self.scenes, 6 * most, 6 * most)
        # Clusters that are held or not there have empty rows; the small shift leaves them at rest.
        diagonal = coarse.diagonal(dim1=1, dim2=2)
        largest = diagonal.amax(1, keepdim=True).clamp_min(1e-300)
        diagonal.add_(1e-10 * largest + (diagonal <= 0) * largest)
        self.factor = torch.linalg.cholesky((coarse + coarse.mT) / 2)

    def only(self, scenes, nodes):
        """The same for some of the scenes (S,) with their ``nodes``."""
        part = object.__new__(_TwoLevel)
        part.most, part.scenes = self.most, len(scenes)
        part.inverse, part.modes, part.factor = self.inverse[nodes], self.modes[nodes], self.factor[scenes]
        place = torch.zeros(self.scenes, dtype=torch.long, device=nodes.device)
        place[scenes] = torch.arange(len(scenes), device=nodes.device)
        part.cluster = place[self.cluster[nodes] // self.most] * self.most + self.cluster[nodes] % self.most
        return part

    def __call__(self, r, free):
        fine = torch.einsum("nij,nj->ni", self.inverse, r)
        load = torch.zeros(self.scenes * self.most, 6, dtype=torch.double, device=r.device)
        load.index_add_(0, self.cluster, torch.einsum("nia,ni->na", self.modes, r))
        rigid = torch.cholesky_solve(load.view(self.scenes, -1, 1), self.factor).view(-1, 6)
        return (fine + torch.einsum("nia,na->ni", self.modes, rigid[self.cluster])) * free


def _solved(blocks, neighbour, owner, scenes, force, free, u, precondition, iterations, tolerance):
    """Displacements at which each scene carries ``force`` but for ``tolerance`` of it, and the steps that took.

    Every scene is solved for itself, by conjugate gradients. Those that are done are left out of the rest: one that
    needs a thousand steps does not make the others wait.
    """
    count, device = len(blocks), blocks.device
    squares = lambda a: torch.zeros(scenes, dtype=torch.double, device=device).index_add_(0, owner, a.square().sum(1))
    goal = tolerance**2 * squares(force * free)
    remainder = lambda: (force - torch.einsum("nkij,nkj->ni", blocks, torch.cat((u, u.new_zeros(1, 3)))[neighbour])) * free
    rest = remainder()
    used = 0
    while used < iterations:
        open_scenes = (squares(rest) > goal).nonzero()[:, 0]
        if not len(open_scenes):
            break
        place = torch.full((scenes,), -1, dtype=torch.long, device=device)
        place[open_scenes] = torch.arange(len(open_scenes), device=device)
        nodes = (place[owner] >= 0).nonzero()[:, 0]
        renamed = torch.full((count + 1,), len(nodes), dtype=torch.long, device=device)
        renamed[nodes] = torch.arange(len(nodes), device=device)
        mine, matrix, beside, loose = place[owner[nodes]], blocks[nodes], renamed[neighbour[nodes]], free[nodes]
        total = lambda a, b: torch.zeros(len(open_scenes), dtype=torch.double, device=device).index_add_(0, mine, (a * b).sum(1))
        solve, wanted = precondition.only(open_scenes, nodes), goal[open_scenes]
        x, r = torch.zeros(len(nodes), 3, dtype=torch.double, device=device), rest[nodes]
        z = solve(r, loose)
        p, rz = z, total(r, z)
        while used < iterations:
            for _ in range(5):  # looking whether some are done costs as much as some steps
                busy = total(r, r) > wanted
                q = torch.einsum("nkij,nkj->ni", matrix, torch.cat((p, p.new_zeros(1, 3)))[beside]) * loose
                alpha = torch.where(busy, rz / total(p, q).clamp_min(1e-300), 0.0)[mine, None]
                x, r = x + alpha * p, r - alpha * q
                z = solve(r, loose)
                new = total(r, z)
                p, rz, used = z + torch.where(busy, new / rz.clamp_min(1e-300), 0.0)[mine, None] * p, new, used + 1
            if int((total(r, r) > wanted).sum()) <= len(open_scenes) // 2:
                break
        u = u.index_add(0, nodes, x)
        rest = rest.index_copy(0, nodes, r)
    return u, used


@torch.no_grad()
def balancing_stress(x, active, volume, gravity, density, dx, shape, *, fixed, supported, normal,
                     poisson=0.3, iterations=1500, tolerance=0.01, chunk=16384):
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
    middle_block = blocks[:, 62].clone()
    # Most of the 125 places around a node of a thin object are empty. Keep those that are not, the first of them.
    there = neighbour < count
    most = int(there.sum(1).max())
    order = there.int().argsort(dim=1, descending=True, stable=True)[:, :most]
    neighbour = neighbour.gather(1, order)
    blocks = blocks.gather(1, order[..., None, None].expand(-1, -1, 3, 3))
    force = mass[:, None] * gravity.double()[owner]

    def apply(u):
        return torch.einsum("nkij,nkj->ni", blocks, torch.cat((u, u.new_zeros(1, 3)))[neighbour])

    position = torch.stack((ids // (size[1] * size[2]) % size[0], ids // size[2] % size[1], ids % size[2]), 1)
    always = fixed.flatten()[ids]
    support = supported.flatten()[ids] & ~always
    direction = normal.double()[owner]
    holding = support.clone()
    u = torch.zeros(count, 3, dtype=torch.double, device=x.device)
    precondition = _TwoLevel(blocks, neighbour, middle_block, owner, position, len(x))
    used = 0
    for rounds in range(20):
        free = (~(always | holding)[:, None]).double()
        u = u * free
        if not rounds:
            precondition.build(free)
        u, steps = _solved(blocks, neighbour, owner, len(x), force, free, u, precondition, iterations - used, tolerance)
        used += steps
        reaction = ((apply(u) - force) * direction).sum(-1)
        sinking = (u * direction).sum(-1) < 0
        change = support & torch.where(holding, reaction < 0, sinking)
        if not change.any() or used >= iterations:
            break
        holding = holding ^ change
    r = (force - apply(u)) * free
    gradient = torch.einsum("pai,paj->pij", u[local], slope)
    trace = gradient.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    stress = torch.zeros((*x.shape[:2], 3, 3), device=x.device)
    stress[active] = (density * (lam * trace * eye + mu * (gradient + gradient.transpose(-1, -2)))).float()
    return stress, {"iterations": used, "residual": float(r.norm() / force.norm().clamp_min(1e-30)), "rounds": rounds + 1}

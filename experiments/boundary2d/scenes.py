"""Three flat scenes and how they really move: finite elements for each object, balls that push each other between them.

Nothing here is shared with the solver that learns (learn.py). Points are 5 mm apart, the meshes twice as fine.
"""
import math

import torch

torch.set_default_dtype(torch.float64)
H, h = 0.005, 0.0025
RHO, NU, TIME, FRAMES, TOP = 1000.0, 0.3, 0.4, 20, 0.04
FRICTION = 0.5


class Scene:
    """objects: (x0, y0, width, height, E, glued to the table)."""

    def __init__(self, name, objects, grips, train, test, device):
        self.name, self.train, self.test = name, train, test
        nodes, tris, obj, E, centre, glued, count = [], [], [], [], [], [], 0
        for i, (x0, y0, w, t, e, glue) in enumerate(objects):
            nx, ny = round(w / h) + 1, round(t / h) + 1
            nodes.append(torch.cartesian_prod(x0 + h * torch.arange(nx), y0 + h * torch.arange(ny)))
            at = lambda a, b: count + a * ny + b
            a, b = torch.meshgrid(torch.arange(nx - 1), torch.arange(ny - 1), indexing="ij")
            a, b = a.flatten(), b.flatten()
            flip = ((a + b) % 2 == 0)[:, None]  # no direction is preferred
            p, q, r, s = at(a, b), at(a + 1, b), at(a + 1, b + 1), at(a, b + 1)
            tris += [torch.where(flip, torch.stack((p, q, r), 1), torch.stack((p, q, s), 1)), torch.where(flip, torch.stack((p, r, s), 1), torch.stack((q, r, s), 1))]
            E += [torch.full((2 * len(a),), e)]
            obj += [torch.full((nx * ny,), i)]
            k, l = torch.meshgrid(torch.arange(1, nx, 2), torch.arange(1, ny, 2), indexing="ij")
            centre.append(at(k.flatten(), l.flatten()))
            glued.append(torch.full((nx * ny,), bool(glue)) & (nodes[-1][:, 1] < y0 + 1e-6))
            count += nx * ny
        self.X = torch.cat(nodes).to(device)
        self.tri, self.obj, self.centre, self.glued = (torch.cat(v).to(device) for v in (tris, obj, centre, glued))
        self.E_of_tri = torch.cat(E).to(device)
        table = torch.cartesian_prod(H / 2 + H * torch.arange(40), 0.02 + H / 2 + H * torch.arange(4)).to(device)
        self.points = torch.cat((table, self.X[self.centre]))
        self.owner = torch.cat((torch.full((len(table),), -1, device=device), self.obj[self.centre]))  # -1 is the table
        self.true_E = torch.cat((torch.full((len(table),), math.nan, device=device), torch.tensor([o[4] for o in objects], device=device)[self.obj[self.centre]]))
        self.known = {}
        self.grips = grips  # name: function of (points, object) -> held

    def held(self, grip, X, owner):
        return self.grips[grip](X[:, 0], X[:, 1], owner)

    def truth(self, grip, move):
        """Places (FRAMES, N, 2) of the points, those of the table first."""
        if (grip, move) not in self.known:
            self.known[grip, move] = self._truth(grip, move)
        return self.known[grip, move]

    @torch.no_grad()
    def _truth(self, grip, move):
        X, tri, dev = self.X, self.tri, self.X.device
        edge = lambda x: torch.stack((x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), -1)
        D = edge(X); area = 0.5 * torch.linalg.det(D); inv = torch.linalg.inv(D)
        m = torch.zeros(len(X), device=dev).index_add(0, tri.flatten(), (RHO * area / 3)[:, None].expand(-1, 3).flatten())
        mu, lam = self.E_of_tri / (2 * (1 + NU)), self.E_of_tri * NU / ((1 + NU) * (1 - 2 * NU))
        speed = math.sqrt(float((lam + 2 * mu).max()) / RHO)
        steps = math.ceil(TIME / FRAMES / (0.25 * h / speed)); dt = TIME / FRAMES / steps
        held, target = self.held(grip, X, self.obj), torch.tensor(move, device=dev) / TIME
        other = self.obj[:, None] != self.obj[None]
        k = 2.0 * float((lam + 2 * mu).max())  # Pa times 1 m of depth: force per metre of overlap
        I, x, v, out = torch.eye(2, device=dev), X.clone(), torch.zeros_like(X), []
        v[held] = target
        anchor = X[self.glued]
        for step in range(FRAMES * steps):
            F = edge(x) @ inv
            a, b = F[:, 0, 0] + F[:, 1, 1], F[:, 1, 0] - F[:, 0, 1]; n = (a * a + b * b).sqrt()
            R = torch.stack((torch.stack((a, -b), -1), torch.stack((b, a), -1)), -2) / n[:, None, None]
            J = torch.linalg.det(F)
            P = 2 * mu[:, None, None] * (F - R) + (lam * (J - 1))[:, None, None] * torch.stack((torch.stack((F[:, 1, 1], -F[:, 1, 0]), -1), torch.stack((-F[:, 0, 1], F[:, 0, 0]), -1)), -2)
            f = -area[:, None, None] * P @ inv.mT
            force = torch.zeros_like(x)
            force.index_add_(0, tri[:, 1], f[..., 0]); force.index_add_(0, tri[:, 2], f[..., 1]); force.index_add_(0, tri[:, 0], -f.sum(-1))
            force[:, 1] -= 9.8 * m
            if len(self.glued) and self.glued.any():
                force[self.glued] -= k * (x[self.glued] - anchor)
            else:
                pass
            # the table, h below the objects at the start, as the objects are above each other
            sink = (TOP + h - x[:, 1]).clamp_min(0); push = k * sink
            slide = v[:, 0]; force[:, 1] += push - 2 * (k * m).sqrt() * 0.2 * v[:, 1] * (sink > 0)
            force[:, 0] -= FRICTION * push * slide / (slide.abs() + 1e-3)
            if other.any():
                d = x[:, None] - x[None]; r = d.norm(dim=-1).clamp_min(1e-9); over = (h - r).clamp_min(0) * other
                i, j = over.nonzero(as_tuple=True)
                if len(i):
                    nrm = d[i, j] / r[i, j][:, None]; rel = v[i] - v[j]; vn = (rel * nrm).sum(-1, keepdim=True); t = rel - vn * nrm
                    p = (k * over[i, j])[:, None]
                    damp = 0.2 * (k * m[i]).sqrt()[:, None]
                    force.index_add_(0, i, p * nrm - damp * vn * nrm - FRICTION * p * t / (t.norm(dim=-1, keepdim=True) + 1e-3))
            v = v + dt * force / m[:, None] - dt * 1.0 * v
            v[held] = target
            x = x + dt * v
            if (step + 1) % steps == 0:
                out.append(x[self.centre])
        moving = torch.stack(out)
        return torch.cat((self.points[self.owner < 0].expand(FRAMES, -1, -1), moving), 1)


def scenes(device):
    low = TOP + h
    top_of_box = low + 0.04 + h
    both = lambda f: f
    return [
        Scene("blocks", [(0.02, low, 0.05, 0.05, 5e4, False), (0.12, low, 0.05, 0.05, 5e4, True)],
              {"top": both(lambda x, y, o: (o >= 0) & (y > low + 0.0399))},
              [("top", (0, .02))], {"higher": ("top", (0, .035)), "sideways": ("top", (.02, 0)), "up and sideways": ("top", (.02, .02))}, device),
        Scene("cloth", [(0.03, low, 0.14, 0.015, 2e4, False)],
              {"left": lambda x, y, o: (o >= 0) & (x < 0.0401), "right": lambda x, y, o: (o >= 0) & (x > 0.1599)},
              [("left", (0, .03))], {"higher": ("left", (0, .045)), "pull sideways": ("left", (-.02, .01)), "OTHER END": ("right", (0, .03))}, device),
        Scene("box", [(0.07, low, 0.06, 0.04, 5e4, False), (0.08, top_of_box, 0.04, 0.03, 5e4, False)],
              {"box": lambda x, y, o: (o == 0) & ((x < 0.0751) | (x > 0.1249)), "upper": lambda x, y, o: (o == 1) & (y > top_of_box + 0.0199)},
              [("box", (0, .02))], {"higher": ("box", (0, .035)), "up and sideways": ("box", (.02, .02)), "UPPER BLOCK": ("upper", (0, .02))}, device),
    ]


def colours(scene, kind):
    """What a photo shows of each point. "right": every object has its own colour. "wrong": real borders do not show, false ones do."""
    x, o = scene.points[:, 0], scene.owner
    if kind == "right":
        return (o + 1).double()
    if scene.name == "blocks":
        return ((o == 1) & (x > 0.145)).double()
    if scene.name == "cloth":
        return ((o == 0) & (x > 0.10)).double()
    return ((o == 0) & (x > 0.10)).double()


if __name__ == "__main__":
    import sys, time
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    dev = torch.device("cuda"); all_scenes = scenes(dev)
    fig, ax = plt.subplots(3, 4, figsize=(22, 11))
    for r, s in enumerate(all_scenes):
        for c, (name, (grip, move)) in enumerate([("TRAIN", s.train[0]), *s.test.items()]):
            t = time.time(); y = s.truth(grip, move); rise = (y[-1] - s.points) * 1e3
            print(s.name, name, "moved mm by object", [[round(float(q), 1) for q in rise[s.owner == i].mean(0)] for i in range(int(s.owner.max()) + 1)], "finite", bool(torch.isfinite(y).all()), "s", round(time.time() - t, 1), flush=True)
            a = ax[r, c]; z = y[-1].cpu() * 1e3; a.scatter(*z.T, c=s.owner.cpu(), cmap="tab10", vmin=-1, vmax=8, s=14); a.set_title(f"{s.name}: {name}"); a.set_aspect("equal"); a.set_xlim(-10, 215); a.set_ylim(15, 150)
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=50)

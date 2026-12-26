"""Complete an observed surface before it enters the simulator, for any object.

Two gaps in the observation matter to MPM. Fingers hide the material they hold,
and sheets are observed so sparsely that they tear. Scenes of a batch are handled
together: the scene index is a fourth coordinate, so neighbours never mix.
"""

from __future__ import annotations

import itertools
from typing import Mapping

import torch

from .data.scene import FACE

SCENE_GAP_M = 1e3


def _nearest(points, cloud, chunk=4096):
    if not len(points):
        return points.new_zeros(0)
    return torch.cat([torch.cdist(part, cloud).amin(1) for part in points.split(chunk)])


def _one_per_cell(points, size):
    cells = torch.floor(points / size).long()
    _, inverse = torch.unique(cells, dim=0, return_inverse=True)
    order = torch.arange(len(points), device=points.device)
    first = torch.full((int(inverse.max()) + 1,), len(points), device=points.device)
    return points[first.scatter_reduce(0, inverse, order, "amin")]


def held_material(cloud, scene: Mapping[str, torch.Tensor], spacing: float, near_m: float = 0.01):
    """Particles between facing surfaces that start next to the object."""
    pairs = scene["kind"].shape[1] // 2
    if not pairs:
        return cloud[:0]
    pick = lambda key: scene[key][:, 0, :2 * pairs].unflatten(1, (pairs, 2))
    center, u, v, normal = (pick(key) for key in ("center", "half_u", "half_v", "normal"))
    faces = (scene["kind"][:, :2 * pairs].unflatten(1, (pairs, 2)) == FACE).all(-1)
    if not faces.any():
        return cloud[:0]
    batch, pair = faces.nonzero(as_tuple=True)
    middle, u, v, normal = center[batch, pair].mean(1), u[batch, pair, 0], v[batch, pair, 0], normal[batch, pair, 0]
    thickness = scene["pair_thickness_m"][batch, pair].clamp_min(2 * spacing)
    counts = torch.stack([(2 * u.norm(dim=-1) / spacing).round(), (2 * v.norm(dim=-1) / spacing).round(),
                          (thickness / spacing).round()], -1).clamp_min(1)
    lattice = torch.cartesian_prod(*(torch.arange(int(n), device=cloud.device) for n in counts.amax(0)))
    keep = (lattice[None] < counts[:, None]).all(-1)
    local = (lattice[None] + 0.5 - counts[:, None] / 2) * spacing
    axes = torch.stack((torch.nn.functional.normalize(u, dim=-1), torch.nn.functional.normalize(v, dim=-1), normal), 1)
    slab = middle[:, None] + local @ axes
    slab = torch.cat((slab, (batch * SCENE_GAP_M)[:, None, None].expand(*slab.shape[:2], 1)), -1)
    distance = _nearest(slab.flatten(0, 1), cloud).view(slab.shape[:2])
    touching = distance.masked_fill(~keep, torch.inf).amin(1) <= near_m
    return slab[keep & touching[:, None] & (distance > spacing)]


def densify(cloud, spacing: float, reach: float = 0.012, rounds: int = 3):
    """Midpoints between neighbours until gaps are near ``spacing``. Returns only the new points."""
    start = len(cloud)
    if not start:
        return cloud
    for _ in range(rounds):
        added = []
        for part in cloud.split(4096):
            distance, index = torch.cdist(part, cloud).topk(min(9, len(cloud)), largest=False)
            middle = (part[:, None] + cloud[index]) / 2
            added.append(middle[(distance > 1.5 * spacing) & (distance < reach)])
        added = torch.cat(added)
        if not len(added):
            break
        added = _one_per_cell(added, spacing)
        added = added[_nearest(added, cloud) > 0.6 * spacing]
        if not len(added):
            break
        cloud = torch.cat((cloud, added))
    return cloud[start:]


def hidden_underside(cloud, scene: Mapping[str, torch.Tensor], spacing: float):
    """Columns from the lowest point of each spot down to the support, where the dataset asks for them."""
    asked = scene.get("underside_depth_m")
    if asked is None or not (asked > 0).any():
        return cloud[:0]
    cloud = cloud[asked[_scene_index(cloud)] > 0]
    owner = _scene_index(cloud)
    normal = scene["plane_normal"].float()
    other = torch.eye(3, device=cloud.device)[normal.abs().argmin(1)]
    first = torch.nn.functional.normalize(torch.linalg.cross(normal, other), dim=1)
    axes = torch.stack((first, torch.linalg.cross(normal, first), normal), 1)
    place = torch.einsum("nij,nj->ni", axes[owner], cloud[:, :3] - scene["plane_point"][owner])
    spots = torch.cat((owner[:, None], torch.floor(place[:, :2] / spacing).long()), 1)
    spots, inverse = torch.unique(spots, dim=0, return_inverse=True)
    lowest = torch.full((len(spots),), torch.inf, device=cloud.device).scatter_reduce(0, inverse, place[:, 2], "amin")
    levels = torch.where(lowest < asked[spots[:, 0]], lowest / spacing, 0.0).long().clamp_min(0)
    level = torch.arange(int(levels.max()), device=cloud.device)
    spot, height = (level[None] < levels[:, None]).nonzero(as_tuple=True)
    local = torch.stack((spots[spot, 1], spots[spot, 2], height), 1) * spacing + spacing / 2
    owner = spots[spot, 0]
    points = scene["plane_point"][owner] + torch.einsum("nij,ni->nj", axes[owner], local)
    return torch.cat((points, (owner * SCENE_GAP_M)[:, None]), 1).float()


class _Voxels:
    """Coarse occupancy of every scene, each on a grid anchored to its own object."""

    def __init__(self, cloud, scenes: int, cell: float):
        self.cell = cell
        scene = _scene_index(cloud)
        big = torch.full((scenes, 3), torch.inf, device=cloud.device)
        index = scene[:, None].expand(-1, 3)
        low = big.scatter_reduce(0, index, cloud[:, :3], "amin")
        high = (-big).scatter_reduce(0, index, cloud[:, :3], "amax")
        self.low = torch.where(low.isfinite(), low, 0.0) - 2 * cell
        self.size = (((high - low).amax(0) / cell).long() + 6).tolist()
        self.wall = torch.zeros((scenes, *self.size), dtype=torch.bool, device=cloud.device)
        self.wall[self.index(cloud)] = True

    def index(self, cloud):
        scene = _scene_index(cloud)
        return (scene, *((cloud[:, :3] - self.low[scene]) / self.cell).long().unbind(1))

    def enclosed(self, share: float = 0.85):
        """Empty cells that meet the surface in nearly every one of 26 directions.

        Recorded surfaces have holes, so requiring a watertight one would fill nothing.
        Open sheets and the gaps between separate parts do not qualify.
        """
        def ahead(cells, step):
            into = [slice(max(-s, 0), n + min(-s, 0)) for s, n in zip(step, self.size)]
            source = [slice(max(s, 0), n + min(s, 0)) for s, n in zip(step, self.size)]
            moved = torch.zeros_like(cells)
            if all(part.stop > part.start for part in into):
                moved[(slice(None), *into)] = cells[(slice(None), *source)]
            return moved

        directions = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
        blocked = torch.zeros(self.wall.shape, dtype=torch.uint8, device=self.wall.device)
        for direction in directions:
            # A diagonal step also meets the cells beside it, or it would slip through a thin wall.
            parts = {tuple(d * k for d, k in zip(direction, keep)) for keep in itertools.product((0, 1), repeat=3)}
            met = torch.stack([ahead(self.wall, part) for part in parts if any(part)]).any(0)
            reach = 1
            while reach < max(self.size):
                met, reach = met | ahead(met, [reach * d for d in direction]), 2 * reach
            blocked += met
        solid = self.wall | (blocked >= share * len(directions))
        # Close single cells that chance alignments of surface holes left open inside.
        around = torch.nn.functional.avg_pool3d(solid[:, None].float(), 3, stride=1, padding=1)[:, 0] * 27
        return (solid | (around > 19.5)) & ~self.wall

    def points(self, cells, spacing: float):
        """A lattice of about ``spacing`` inside the marked cells."""
        found = cells.nonzero()
        per_axis = max(1, round(self.cell / spacing))
        step = (torch.arange(per_axis, device=cells.device) + 0.5) / per_axis
        points = self.low[found[:, 0], None] + (found[:, None, 1:] + torch.cartesian_prod(step, step, step)[None]) * self.cell
        scene = (found[:, :1] * SCENE_GAP_M)[:, None].expand(*points.shape[:2], 1)
        return torch.cat((points, scene), -1).flatten(0, 1).float()


def _scene_index(cloud):
    return (cloud[:, 3] / SCENE_GAP_M).round().long()


def thick_cells(solid, thickness_cells: int):
    """Cells inside some solid cube of ``thickness_cells`` per side (a morphological opening)."""
    low, high = (thickness_cells - 1) // 2, thickness_cells // 2
    pool = lambda x, before, after: torch.nn.functional.max_pool3d(
        torch.nn.functional.pad(x, (before, after) * 3), thickness_cells, stride=1)
    fits = 1 - pool((~solid)[:, None].float(), low, high)
    return pool(fits, high, low)[:, 0] > 0.5


def relative_volume(points, active, cell: float):
    """Share of a ``cell`` cube each particle stands for, so crowding adds no weight or stiffness."""
    scene = torch.arange(len(points), device=points.device)[:, None].expand(points.shape[:2])[active]
    cells = torch.cat((scene[:, None], torch.floor(points[active] / cell).long()), 1)
    _, inverse, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    volume = torch.ones(points.shape[:2], device=points.device)
    volume[active] = 1.0 / counts[inverse].float()
    return volume


@torch.no_grad()
def fill_particles(points, active, scene: Mapping[str, torch.Tensor], spacing: float = 0.0025,
                   thin_spacing: float | None = None, thin_below: float = 0.025, cell: float = 0.005):
    """Extra particles (B, M, 3) and their mask for observed points (B, N, 3).

    Parts thinner than ``thin_below`` are filled at ``thin_spacing``, the rest at ``spacing``.
    """
    batch = torch.arange(len(points), device=points.device)[:, None].expand(points.shape[:2])
    cloud = torch.cat((points, batch[..., None] * SCENE_GAP_M), -1)[active].float()
    extra = held_material(cloud, scene, spacing)
    extra = torch.cat((extra, densify(torch.cat((cloud, extra)), spacing)))
    extra = torch.cat((extra, hidden_underside(torch.cat((cloud, extra)), scene, spacing)))
    surface = torch.cat((cloud, extra))
    voxels = _Voxels(surface, len(points), cell)
    enclosed = voxels.enclosed()
    if thin_spacing is None or thin_spacing >= spacing:
        extra = torch.cat((extra, voxels.points(enclosed, spacing)))
    else:
        thick = thick_cells(enclosed | voxels.wall, max(2, round(thin_below / cell)))
        thin = surface[~thick[voxels.index(surface)]]
        extra = torch.cat((extra, densify(thin, thin_spacing), voxels.points(enclosed & thick, spacing),
                           voxels.points(enclosed & ~thick, thin_spacing)))
    owner = _scene_index(extra)
    counts = torch.bincount(owner, minlength=len(points))
    order = owner.argsort(stable=True)
    slot = torch.arange(len(extra), device=points.device) - (counts.cumsum(0) - counts)[owner[order]]
    out = points[:, :1].repeat(1, int(counts.max()), 1).float()
    mask = torch.zeros(out.shape[:2], dtype=torch.bool, device=points.device)
    out[owner[order], slot], mask[owner[order], slot] = extra[order, :3], True
    return out, mask

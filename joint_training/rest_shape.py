"""The shape an object has when nothing bends it, for objects that are first seen bent.

A rope that lies in a curve on a table is a straight rope held by friction, and a wrinkled cloth is a flat
one. Taking the first frame as the natural shape would make them spring back to the curve or the wrinkle.
What is narrow or thin where a point lies is therefore taken as bent from straight or flat; the rest keeps
its first shape. Only the shape around each point decides, never what the object is.
"""

from __future__ import annotations

import torch

from .particle_fill import SCENE_GAP_M

REACH_M = 0.03  # how far around a point its bend is measured
NARROW = 0.25  # spread over reach up to which a cord counts as narrow: 30 mm across, or 21 mm if only its surface is filled
LIMIT = 0.4  # a bend stretches or squeezes no point more than this


def _groups(cloud, size: int = 512):
    """Indices of points that lie together, so that few others are near any point of a group."""
    _, place = torch.unique(torch.floor(cloud / REACH_M).long(), dim=0, return_inverse=True)
    return place.argsort(stable=True).split(size)


def _neighbours(part, around):
    close = ((around >= part.amin(0) - REACH_M) & (around <= part.amax(0) + REACH_M)).all(1).nonzero()[:, 0]
    near = torch.cdist(part, around[close], compute_mode="donot_use_mm_for_euclid_dist") < REACH_M
    kept = near.any(0)
    return near[:, kept].float(), close[kept]


def _axes(near, other):
    """Spread over reach and directions, from the thinnest to the longest, of the neighbours of each point."""
    count = near.sum(1).clamp_min(1)
    offset = other[None] - (near @ other / count[:, None])[:, None]
    spread, axes = torch.linalg.eigh(torch.einsum("pn,pni,pnj->pij", near, offset, offset) / count[:, None, None])
    return spread.clamp_min(0).sqrt() / REACH_M, axes


def _fitted(near, terms, value):
    """Least-squares coefficients (P, terms, values) over the neighbours of each point."""
    weight = 1e-3 * near.sum(1).clamp_min(1)[:, None, None] * torch.eye(terms.shape[-1], device=terms.device)
    normal = torch.einsum("pn,pni,pnj->pij", near, terms, terms) + weight
    return torch.linalg.solve(normal, torch.einsum("pn,pni,pnj->pij", near, terms, value))


def _line(near, local):
    """Middle line y(t), z(t) through the neighbours, with t along the longest direction."""
    t = local[..., 2]
    return _fitted(near, torch.stack((torch.ones_like(t), t, t * t), -1), local[..., :2])


def _surface(near, local):
    """Middle surface h(u, v) through the neighbours, over the two longest directions."""
    u, v = local[..., 1], local[..., 2]
    return _fitted(near, torch.stack((torch.ones_like(u), u, v, 0.5 * u * u, u * v, 0.5 * v * v), -1), local[..., :1])[..., 0]


def _kinds(spread, count):
    """Which points lie in a cord and which in a sheet.

    The width of a cord is nearer to its thickness than to its length, which also holds at its ends, and a
    sheet is at most half as thick as it is wide. The rest is neither.
    """
    thick, wide, long = spread.unbind(1)
    cord = (wide.square() < thick * long) & (wide < NARROW) & (count >= 12)
    return cord, ~cord & (thick < 0.5 * wide) & (count >= 12)


@torch.no_grad()
def bent_from_rest(points, active):
    """Deformation (B, N, 3, 3) that bends the natural shape into the seen one, the identity where nothing is thin.

    Bending by the curvature k stretches what lies at the distance z outside the middle by k z along the bend.
    The middle is found first: observed points lie unevenly around it, and would make it waver.
    """
    eye = torch.eye(3, device=points.device)
    out = eye.expand(*points.shape[:2], 3, 3).clone()
    scene = torch.arange(len(points), device=points.device)[:, None].expand(points.shape[:2])[active]
    cloud = torch.cat((points[active].float(), scene[:, None] * SCENE_GAP_M), 1)
    if not len(cloud):
        return out
    _, cell = torch.unique(torch.floor(cloud / 0.005).long(), dim=0, return_inverse=True)
    around = torch.zeros(int(cell.max()) + 1, 4, device=cloud.device).index_add_(0, cell, cloud)
    around = around / torch.bincount(cell)[:, None]  # one point for each filled cell: equal weight for equal volume

    middle, thin_cell = torch.empty_like(around), torch.zeros(len(around), dtype=torch.bool, device=around.device)
    for group in _groups(around):
        part = around[group]
        near, kept = _neighbours(part, around)
        spread, axes = _axes(near, around[kept, :3])
        cord, sheet = _kinds(spread, near.sum(1))
        thin_cell[group] = cord | sheet
        local = torch.einsum("pni,pij->pnj", around[kept, :3][None] - part[:, None, :3], axes) / REACH_M
        zero = torch.zeros_like(part[:, :1])
        shift = torch.cat((_line(near, local)[:, 0], zero), 1) * cord[:, None]
        shift = shift + torch.cat((_surface(near, local)[:, :1], zero, zero), 1) * sheet[:, None]
        middle[group] = torch.cat((part[:, :3] + REACH_M * torch.einsum("pij,pj->pi", axes, shift), part[:, 3:]), 1)

    # Only what lies in or next to a thin cell can be thin itself.
    beside, thin_cells = torch.zeros_like(thin_cell), around[thin_cell]
    for group in _groups(around):
        close = ((thin_cells >= around[group].amin(0) - 0.01) & (thin_cells <= around[group].amax(0) + 0.01)).all(1)
        if close.any():
            beside[group] = (torch.cdist(around[group], thin_cells[close], compute_mode="donot_use_mm_for_euclid_dist") < 0.01).any(1)
    candidates = beside[cell].nonzero()[:, 0]
    result = eye.expand(len(cloud), 3, 3).clone()
    for group in _groups(cloud[candidates]) if len(candidates) else ():
        group = candidates[group]
        part = cloud[group]
        near, kept = _neighbours(part, around)
        cord, sheet = _kinds(_axes(near, around[kept, :3])[0], near.sum(1))
        thin = cord | sheet
        if not thin.any():
            continue
        group, part, near, cord, sheet = group[thin], part[thin], near[thin], cord[thin], sheet[thin]
        _, axes = _axes(near, middle[kept, :3])
        local = torch.einsum("pni,pij->pnj", middle[kept, :3][None] - part[:, None, :3], axes) / REACH_M

        line, zero = _line(near, local), torch.zeros_like(part[:, :1])
        slope = torch.cat((line[:, 1], zero + 1), 1)
        along = torch.nn.functional.normalize(slope, dim=1)
        across = lambda vector: vector - (vector * along).sum(1, keepdim=True) * along
        bend = across(torch.cat((2 * line[:, 2], zero), 1) / slope.square().sum(1, keepdim=True))
        away = across(torch.cat((-line[:, 0], zero), 1))  # from the middle line to the point
        of_cord = -(bend * away).sum(1).clamp(-LIMIT, LIMIT)[:, None, None] * along[:, :, None] * along[:, None, :]

        surface = _surface(near, local)
        curve = torch.stack((surface[:, 3], surface[:, 4], surface[:, 4], surface[:, 5]), 1).view(-1, 2, 2)
        value, turn = torch.linalg.eigh(curve * surface[:, 0, None, None])  # the point lies at -h(0, 0)
        of_sheet = torch.zeros_like(of_cord)
        of_sheet[:, 1:, 1:] = turn @ torch.diag_embed(value.clamp(-LIMIT, LIMIT)) @ turn.mT

        change = of_cord * cord[:, None, None] + of_sheet * sheet[:, None, None]
        result[group] = eye + axes @ change @ axes.mT
    out[active] = result.to(out.dtype)
    return out

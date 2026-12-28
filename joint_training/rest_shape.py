"""The shape an object has when nothing bends it, for objects that are first seen bent.

A rope that lies in a curve on a table is a straight rope held by friction, and a wrinkled cloth is a flat
one. Taking the first frame as the natural shape would make them spring back to the curve or the wrinkle.
What is narrow or thin where a point lies is therefore taken as bent from straight or flat; the rest keeps
its first shape. Only the shape around each point decides, never what the object is.
"""

from __future__ import annotations

import torch

from .neighbour_sums import Neighbours
from .particle_fill import SCENE_GAP_M

REACH_M = 0.03  # how far around a point its bend is measured
NARROW = 0.25  # spread over reach up to which a cord counts as narrow: 30 mm across, or 21 mm if only its surface is filled
LIMIT = 0.4  # a bend stretches or squeezes no point more than this


def _axes(count, moment):
    """Spread over reach and directions, from the thinnest to the longest, of the neighbours of each point."""
    spread, axes = torch.linalg.eigh(moment)
    return spread.clamp_min(0).sqrt() / REACH_M, axes


def _solved(matrix, value, count):
    """Least-squares coefficients from normal equations, held a little so that few neighbours are enough."""
    hold = 1e-3 * count.clamp_min(1)[:, None, None] * torch.eye(matrix.shape[-1], device=matrix.device)
    return torch.linalg.solve(matrix + hold, value)


def _middle(neighbours, points, value, axes, count):
    """Coefficients of the middle line y(t), z(t) (N, 3, 2) and of the middle surface h(u, v) (N, 6) through the neighbours.

    t runs along the longest direction, u and v along the two longest.
    """
    line, line_value, surface, surface_value = neighbours.curve(points, value, axes)
    return _solved(line, line_value, count), _solved(surface, surface_value[..., None], count)[..., 0]


def _kinds(spread, count):
    """Which points lie in a cord and which in a sheet.

    The width of a cord is nearer to its thickness than to its length, which also holds at its ends, and a
    sheet is at most half as thick as it is wide. The rest is neither.
    """
    thick, wide, long = spread.unbind(-1)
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

    neighbours = Neighbours(around, REACH_M, SCENE_GAP_M)
    count, moment = neighbours.spread(around, around)
    spread, axes = _axes(count, moment)
    cord, sheet = _kinds(spread, count)
    line, surface = _middle(neighbours, around, around, axes, count)
    zero = torch.zeros_like(around[:, :1])
    shift = torch.cat((line[:, 0], zero), 1) * cord[:, None] + torch.cat((surface[:, :1], zero, zero), 1) * sheet[:, None]
    middle = around[:, :3] + REACH_M * (axes @ shift[..., None])[..., 0]

    # Only what lies in or next to a thin cell can be thin itself.
    result = eye.expand(len(cloud), 3, 3).clone()
    thin = cord | sheet
    if thin.any():
        chosen = Neighbours(around[thin], 0.01, SCENE_GAP_M).near(around)[cell].nonzero()[:, 0]
        count, moment = neighbours.spread(cloud[chosen], around)
        cord, sheet = _kinds(_axes(count, moment)[0], count)
        thin = cord | sheet
        chosen, cord, sheet, count = chosen[thin], cord[thin], sheet[thin], count[thin]
        part = cloud[chosen]
        _, axes = _axes(*neighbours.spread(part, middle))
        line, surface = _middle(neighbours, part, middle, axes, count)
        zero = torch.zeros_like(part[:, :1])
        slope = torch.cat((line[..., 1, :], zero + 1), -1)
        along = torch.nn.functional.normalize(slope, dim=-1)
        across = lambda vector: vector - (vector * along).sum(-1, keepdim=True) * along
        bend = across(torch.cat((2 * line[..., 2, :], zero), -1) / slope.square().sum(-1, keepdim=True))
        away = across(torch.cat((-line[..., 0, :], zero), -1))  # from the middle line to the point
        of_cord = -(bend * away).sum(-1).clamp(-LIMIT, LIMIT)[..., None, None] * along[..., :, None] * along[..., None, :]

        curve = torch.stack((surface[..., 3], surface[..., 4], surface[..., 4], surface[..., 5]), -1).unflatten(-1, (2, 2))
        value, turn = torch.linalg.eigh(curve * surface[..., 0, None, None])  # the point lies at -h(0, 0)
        of_sheet = torch.zeros_like(of_cord)
        of_sheet[..., 1:, 1:] = turn @ torch.diag_embed(value.clamp(-LIMIT, LIMIT)) @ turn.mT

        change = of_cord * cord[..., None, None] + of_sheet * sheet[..., None, None]
        result[chosen] = eye + axes @ change @ axes.mT
    out[active] = result.to(out.dtype)
    return out

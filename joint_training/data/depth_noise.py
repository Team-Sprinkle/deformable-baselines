"""Correction of depth-camera noise, for datasets that observe objects with such cameras."""

from __future__ import annotations

import torch


def _neighbours(part, around, reach):
    near = torch.cdist(part, around) < reach
    kept = near.any(0)
    return near[:, kept].float(), around[kept]


def _axes(near, other, reach):
    """Spread over reach and directions, from the thinnest to the longest, of the neighbours of each point."""
    count = near.sum(1).clamp_min(1)
    offset = other[None] - (near @ other / count[:, None])[:, None]
    spread, axes = torch.linalg.eigh(torch.einsum("pn,pni,pnj->pij", near, offset, offset) / count[:, None, None])
    return spread.clamp_min(0).sqrt() / reach, axes


def _fitted(near, terms, value):
    """Least-squares coefficients (P, terms, values) over the neighbours of each point."""
    weight = 1e-3 * near.sum(1).clamp_min(1)[:, None, None] * torch.eye(terms.shape[-1], device=terms.device)
    normal = torch.einsum("pn,pni,pnj->pij", near, terms, terms) + weight
    return torch.linalg.solve(normal, torch.einsum("pn,pni,pnj->pij", near, terms, value))


def _surface(near, local):
    """Surface h(u, v) through the neighbours, over the two longest directions."""
    u, v = local[..., 1], local[..., 2]
    return _fitted(near, torch.stack((torch.ones_like(u), u, v, 0.5 * u * u, u * v, 0.5 * v * v), -1), local[..., :1])[..., 0]


def _local(part, other, axes, reach):
    return torch.einsum("pni,pij->pnj", other[None] - part[:, None], axes) / reach


@torch.no_grad()
def without_depth_noise(points: torch.Tensor, noise_m: float, reach: float = 0.01) -> torch.Tensor:
    """Points (N, 3) moved onto the smooth surface through their neighbours.

    Depth noise makes a sheet look thicker than it is. Where the points around one spread sideways like a
    surface, and stray from the curved surface fitted through them by no more than ``noise_m``, the depth
    error of the cameras, that spread is not thickness. Curved surfaces keep their shape, and what is as
    narrow as it is thick, like a cord, is left alone.
    """
    moved = []
    for part in points.float().split(1024):
        near, other = _neighbours(part, points.float(), reach)
        spread, axes = _axes(near, other, reach)
        local = _local(part, other, axes, reach)
        fit = _surface(near, local)
        u, v = local[..., 1], local[..., 2]
        height = torch.einsum("pni,pi->pn", torch.stack((torch.ones_like(u), u, v, 0.5 * u * u, u * v, 0.5 * v * v), -1), fit)
        stray = ((near * (local[..., 0] - height) ** 2).sum(1) / near.sum(1).clamp_min(1)).sqrt() * reach
        surface = (stray <= noise_m) & (spread[:, 1] >= 0.3) & (near.sum(1) >= 12)
        moved.append(torch.where(surface[:, None], part + fit[:, :1] * reach * axes[:, :, 0], part))
    return torch.cat(moved).to(points.dtype) if moved else points

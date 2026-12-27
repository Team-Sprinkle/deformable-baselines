"""From what a dataset observed to the complete object that a simulator needs.

All datasets hand over the same description: points of the first frame and a scene (``data/scene.py``). This
stage makes a full body out of them, the same way for every dataset, and knows neither where the points come
from nor which simulator follows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .particle_fill import fill_particles, relative_volume, restore_hidden_volume
from .rest_shape import bent_from_rest


@dataclass(frozen=True)
class CompleteObject:
    """Particles of B objects. The first of them are the given points, in their order."""

    position: torch.Tensor  # (B, N, 3)
    active: torch.Tensor  # (B, N), False for padding
    volume: torch.Tensor | None  # (B, N), relative; None when all are equal
    bend: torch.Tensor | None  # (B, N, 3, 3), deformation from the natural shape to the first frame; None without one


@dataclass(frozen=True)
class Postprocess:
    """``spacing_m`` None keeps the given points as they are."""

    spacing_m: float | None = 0.0025
    thin_spacing_m: float | None = None
    thin_below_m: float = 0.025
    cell_m: float = 0.01

    def __call__(self, points: torch.Tensor, active: torch.Tensor, scene: Mapping[str, torch.Tensor], kept_bend: torch.Tensor | None = None) -> CompleteObject:
        """``kept_bend`` (B,) is the share of the first bend that has become the natural shape, 0 by default."""
        volume = bend = None
        if self.spacing_m is not None:
            inside, inside_active = fill_particles(
                points.detach(), active, scene, self.spacing_m, self.thin_spacing_m, self.thin_below_m, self.cell_m)
            points, active = torch.cat((points, inside), 1), torch.cat((active, inside_active), 1)
            volume = relative_volume(points.detach(), active, self.spacing_m)
            volume = restore_hidden_volume(points.detach(), active, volume, scene, self.cell_m)
        if scene["starts_bent"].any():
            bend = bent_from_rest(points.detach(), active & scene["starts_bent"].bool()[:, None])
            if kept_bend is not None:
                straight = torch.eye(3, device=bend.device)
                bend = straight + (1 - kept_bend.detach())[:, None, None, None] * (bend - straight)
        return CompleteObject(points, active, volume, bend)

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
from .reuse import Reuse, fingerprints

PREPARED = Reuse()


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
        if self.spacing_m is None and not scene["starts_bent"].any():
            return CompleteObject(points, active, None, None)
        given, first = points.shape[1], points.detach()
        kept = first.new_zeros(len(first)) if kept_bend is None else kept_bend.detach()
        start = {key: value[:, :1] if key in {"body_rotation", "body_position"} else value
                 for key, value in scene.items() if torch.is_tensor(value) and key != "intervals_s"}
        settings = first.new_tensor([self.spacing_m or 0, self.thin_spacing_m or 0, self.thin_below_m, self.cell_m]).expand(len(first), -1)
        used = first * active[..., None]
        keys = fingerprints(used, active, kept[:, None], settings, *(start[key].flatten(1) if start[key].ndim > 1 else start[key][:, None] for key in sorted(start)))
        parts = PREPARED(keys, lambda new: self._prepare(first[new], active[new], {key: value[new] for key, value in start.items()}, kept[new]), first.device)

        added = max(len(part[0]) for part in parts)
        points = torch.cat((points, points.detach()[:, :1].repeat(1, added, 1)), 1)
        active = torch.cat((active, torch.zeros(len(active), added, dtype=torch.bool, device=active.device)), 1)
        volume = None if parts[0][1] is None else first.new_zeros(active.shape)
        bend = None if parts[0][2] is None else torch.eye(3, device=first.device).repeat(*active.shape, 1, 1)
        for index, (inside, share, bent) in enumerate(parts):
            size = given + len(inside)
            points[index, given:size], active[index, given:size] = inside, True
            if volume is not None:
                volume[index, :size] = share
            if bend is not None:
                bend[index, :size] = bent
        return CompleteObject(points, active, volume, bend)

    def _prepare(self, points, active, scene, kept_bend):
        """What each scene needs besides its points: the added ones, all volumes and all bends."""
        given = points.shape[1]
        volume = bend = None
        if self.spacing_m is not None:
            inside, inside_active = fill_particles(
                points, active, scene, self.spacing_m, self.thin_spacing_m, self.thin_below_m, self.cell_m)
            points, active = torch.cat((points, inside), 1), torch.cat((active, inside_active), 1)
            volume = relative_volume(points, active, self.spacing_m)
            volume = restore_hidden_volume(points, active, volume, scene, self.cell_m)
        bend = bent_from_rest(points, active & scene["starts_bent"].bool()[:, None])
        straight = torch.eye(3, device=bend.device)
        bend = straight + (1 - kept_bend)[:, None, None, None] * (bend - straight)
        sizes = (given + active[:, given:].sum(1)).tolist()  # the added ones stand first
        return [(points[index, given:size].clone(), None if volume is None else volume[index, :size].clone(), bend[index, :size].clone())
                for index, size in enumerate(sizes)]

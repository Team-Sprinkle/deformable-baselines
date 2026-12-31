"""From what a dataset observed to the complete object that a simulator needs.

All datasets hand over the same description: points of the first frame and a scene (``data/scene.py``). This
stage makes a full body out of them, the same way for every dataset, and knows neither where the points come
from nor which simulator follows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .particle_fill import between_pads, fill_particles, relative_volume, restore_hidden_volume
from .rest_shape import bent_from_rest
from .reuse import Reuse, fingerprints

PREPARED, NEAREST = Reuse(), Reuse()


@dataclass(frozen=True)
class CompleteObject:
    """Particles of B objects. The first of them are the given points, in their order. Stray ones are not ``active``."""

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
                 for key, value in scene.items() if torch.is_tensor(value) and key not in {"intervals_s", "body_felt", "body_pad"}}
        if self.spacing_m is not None and scene.get("body_felt") is not None:
            start.update(first_touches(scene))
        settings = first.new_tensor([self.spacing_m or 0, self.thin_spacing_m or 0, self.thin_below_m, self.cell_m]).expand(len(first), -1)
        used = first * active[..., None]
        keys = fingerprints(used, active, kept[:, None], settings, *(start[key].flatten(1) if start[key].ndim > 1 else start[key][:, None] for key in sorted(start)))
        parts = PREPARED(keys, lambda new: self._prepare(first[new], active[new], {key: value[new] for key, value in start.items()}, kept[new]), first.device)

        added = max(len(part[0]) for part in parts)
        points = torch.cat((points, points.detach()[:, :1].repeat(1, added, 1)), 1)
        active = torch.cat((active, torch.zeros(len(active), added, dtype=torch.bool, device=active.device)), 1)
        volume = None if parts[0][1] is None else first.new_zeros(active.shape)
        bend = None if parts[0][2] is None else torch.eye(3, device=first.device).repeat(*active.shape, 1, 1)
        for index, (inside, share, bent, stray) in enumerate(parts):
            size = given + len(inside)
            points[index, given:size], active[index, given:size] = inside, True
            active[index, :given] &= ~stray
            if volume is not None:
                volume[index, :size] = share
            if bend is not None:
                bend[index, :size] = bent
        return CompleteObject(points, active, volume, bend)

    def _held(self, points, active, scene):
        """The particles with those that fingers hide which feel something between them."""
        extra = []
        for index in range(len(points)):
            found = [points[index, active[index]]]
            for hand in range(0, scene["grip"].shape[1], 2):
                if scene["grip"][index, hand]:
                    pads = (scene[key][index, hand:hand + 2] for key in ("grip_rotation", "grip_position", "grip_pad"))
                    found.append(between_pads(torch.cat(found), *pads, self.spacing_m))
            extra.append(torch.cat(found[1:]) if len(found) > 1 else points[index, :0])
        # The added particles of a scene have to stand together, before its padding.
        sizes = [int(active[index].nonzero()[-1]) + 1 for index in range(len(points))]
        total = max(size + len(more) for size, more in zip(sizes, extra))
        room = max(total - points.shape[1], 0)
        points = torch.cat((points, points[:, :1].repeat(1, room, 1)), 1)
        active = torch.cat((active, active.new_zeros(len(active), room)), 1)
        for index, (size, more) in enumerate(zip(sizes, extra)):
            points[index, size:size + len(more)], active[index, size:size + len(more)] = more, True
        return points, active

    def _prepare(self, points, active, scene, kept_bend):
        """What each scene needs besides its points: the added ones, all volumes, all bends, and which of its points are stray."""
        given = points.shape[1]
        stray = strays(points, active, self.cell_m)
        active = active & ~stray
        volume = bend = None
        if self.spacing_m is not None:
            inside, inside_active = fill_particles(
                points, active, scene, self.spacing_m, self.thin_spacing_m, self.thin_below_m, self.cell_m)
            points, active = torch.cat((points, inside), 1), torch.cat((active, inside_active), 1)
            if "grip" in scene:
                points, active = self._held(points, active, scene)
            volume = relative_volume(points, active, self.spacing_m)
            volume = restore_hidden_volume(points, active, volume, scene, self.cell_m)
        bend = bent_from_rest(points, active & scene["starts_bent"].bool()[:, None])
        straight = torch.eye(3, device=bend.device)
        bend = straight + (1 - kept_bend)[:, None, None, None] * (bend - straight)
        sizes = (given + active[:, given:].sum(1)).tolist()  # the added ones stand first
        return [(points[index, given:size].clone(), None if volume is None else volume[index, :size].clone(), bend[index, :size].clone(), stray[index].clone())
                for index, size in enumerate(sizes)]


def strays(points: torch.Tensor, active: torch.Tensor, cell_m: float) -> torch.Tensor:
    """Which of the ``points`` (B, N, 3) are tracked by mistake: those that no other point is near enough to share a grid node with.

    Nothing could hold such a point, whatever the object is made of. A spline reaches 3 cells in each direction.
    """
    place = points.masked_fill(~active[..., None], torch.inf)
    alone = torch.cat([((part[:, :, None] - place[:, None]).abs().amax(-1) < 3 * cell_m).sum(-1) <= 1 for part in place.split(1024, 1)], 1) & active
    return alone & (active & ~alone).any(1, keepdim=True)


def first_touches(scene: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The pads (B, G) of every hand when it first feels the object, and whether it ever does."""
    touches = scene["body_felt"]
    at = touches.int().argmax(1)
    row, part = torch.meshgrid(*(torch.arange(n, device=touches.device) for n in at.shape), indexing="ij")
    return {"grip": touches.any(1), "grip_pad": scene["body_pad"],
            "grip_rotation": scene["body_rotation"][row, at, part], "grip_position": scene["body_position"][row, at, part]}


def shared(values: torch.Tensor, known: torch.Tensor, points: torch.Tensor, cell_m: float) -> torch.Tensor:
    """``values`` (B, G, D) of ``points`` (B, G, 3), each averaged with those about a grid cell around it.

    The known ones go to a grid with the solver's splines and come back. Neighbours thus depend on each other, and
    nothing varies faster than the simulation can resolve. A value that is the same everywhere stays as it is.
    """
    place = points.detach().double() / cell_m
    place = place - torch.where(known[..., None], place, torch.inf).amin(1, keepdim=True).floor() + 2
    place = torch.where(known[..., None], place, 2.0)
    base = (place - 0.5).long()
    f = (place - base).to(values.dtype)
    w = torch.stack((0.5 * (1.5 - f) ** 2, 0.75 - (f - 1) ** 2, 0.5 * (f - 0.5) ** 2), -2)  # (B, G, 3, 3), node by axis
    offset = torch.cartesian_prod(*[torch.arange(3, device=points.device)] * 3)
    weight = w[..., offset[:, 0], 0] * w[..., offset[:, 1], 1] * w[..., offset[:, 2], 2] * known[..., None]
    node = base[:, :, None] + offset
    size = node.amax((0, 1, 2)) + 1
    scene = torch.arange(len(points), device=points.device)[:, None, None]
    flat = ((scene * size[0] + node[..., 0]) * size[1] + node[..., 1]) * size[2] + node[..., 2]
    names, flat = torch.unique(flat, return_inverse=True)
    amount = weight.new_zeros(len(names)).index_add_(0, flat.flatten(), weight.flatten())
    total = values.new_zeros(len(names), values.shape[2]).index_add(0, flat.flatten(), (weight[..., None] * values[:, :, None]).flatten(0, 2))
    mean = total / amount.clamp_min(1e-12)[:, None]
    return torch.where(known[..., None], (weight[..., None] * mean[flat]).sum(2), values)


def spread(values: torch.Tensor, known: torch.Tensor, points: torch.Tensor, active: torch.Tensor, count: int = 8) -> torch.Tensor:
    """``values`` (B, G, D) of the first G points, for all of ``points`` (B, N, 3): the others take the mean of near ones.

    ``known`` (B, G) says which values exist. Near ones weigh by one over distance. Gradients reach ``values``.
    """
    given = values.shape[1]
    points = points.detach()

    def near(new):
        found = []
        for index in new.tolist():
            source = known[index].nonzero()[:, 0]
            wanted = active[index].clone()
            wanted[:given] &= ~known[index]
            wanted = wanted.nonzero()[:, 0]
            parts = [torch.cdist(part, points[index, source]).topk(min(count, len(source)), largest=False) for part in points[index, wanted].split(4096)]
            if not parts:
                found.append((wanted, wanted.new_zeros(0, 1), points.new_zeros(0, 1)))
                continue
            weight = 1 / torch.cat([part.values for part in parts]).clamp_min(1e-5)
            found.append((wanted, source[torch.cat([part.indices for part in parts])], weight / weight.sum(1, keepdim=True)))
        return found

    keys = fingerprints(points * active[..., None], active, known)
    out = torch.cat((values * known[..., None], values.new_zeros(len(points), points.shape[1] - given, values.shape[2])), 1)
    rows = []
    for index, (wanted, source, weight) in enumerate(NEAREST(keys, near, points.device)):
        rows.append(out[index].index_copy(0, wanted, (values[index][source] * weight[..., None]).sum(1)) if len(wanted) else out[index])
    return torch.stack(rows)

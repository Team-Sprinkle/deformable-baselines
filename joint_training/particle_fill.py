"""Complete an observed surface before it enters the simulator, for any object.

Two gaps in the observation matter to MPM. Cameras above an object miss its underside,
and sheets are observed so sparsely that they tear. Scenes of a batch are handled
together: the scene index is a fourth coordinate, so neighbours never mix.
"""

from __future__ import annotations

import itertools
from typing import Mapping

import torch

from .neighbour_sums import Neighbours

SCENE_GAP_M = 1e3


def _one_per_cell(points, size):
    """Indices of one point in every cell of ``size``, the first."""
    cells = torch.floor(points / size).long()
    _, inverse = torch.unique(cells, dim=0, return_inverse=True)
    order = torch.arange(len(points), device=points.device)
    first = torch.full((int(inverse.max()) + 1,), len(points), device=points.device)
    return first.scatter_reduce(0, inverse, order, "amin")


def densify(cloud, spacing: float, reach: float = 2.0, farthest: float = 0.03, rounds: int = 3):
    """Midpoints between neighbours until gaps are near ``spacing``. Returns only the new points.

    A gap is closed when it is at most ``reach`` times as wide as the points on both sides of it stand apart. That
    is the distance to the third nearest, up to ``farthest``. So a surface that was recorded sparsely is closed,
    and folds or parts that lie farther apart than its points stay apart.
    """
    start = len(cloud)
    if not start:
        return cloud
    distance, _ = Neighbours(cloud, farthest, SCENE_GAP_M).nearest(cloud, 4)  # the first is the point itself
    limit = reach * distance[:, 3].clamp(max=farthest)
    for _ in range(rounds):
        distance, index = Neighbours(cloud, farthest, SCENE_GAP_M).nearest(cloud, 9)
        allowed = torch.minimum(limit[:, None], limit[index])
        chosen = (distance > 1.5 * spacing) & (distance < allowed)
        added, narrower = ((cloud[:, None] + cloud[index]) / 2)[chosen], allowed[chosen] / 2
        limit = limit / 2  # what is left of a closed gap is half as wide
        if not len(added):
            break
        first = _one_per_cell(added, spacing)
        added, narrower = added[first], narrower[first]
        free = ~Neighbours(cloud, 0.6 * spacing, SCENE_GAP_M).near(added)
        if not free.any():
            break
        cloud, limit = torch.cat((cloud, added[free])), torch.cat((limit, narrower[free]))
    return cloud[start:]


def hidden_underside(cloud, scene: Mapping[str, torch.Tensor], spacing: float, cell: float = 0.005):
    """The part below what the cameras saw, for scenes whose cameras all look from above.

    Along the outline seen from above, the lowest point seen is where the object is widest. The underside is
    the mirror image of the top about that height, and never reaches below the support. This holds for objects
    that lie, hang or are held: a sheet stays thin and a round bar becomes round.
    """
    hidden = scene["underside_hidden"].bool()
    cloud = cloud[hidden[_scene_index(cloud)]]
    if not len(cloud):
        return cloud
    owner = _scene_index(cloud)
    normal = scene["plane_normal"].float()
    other = torch.eye(3, device=cloud.device)[normal.abs().argmin(1)]
    first = torch.nn.functional.normalize(torch.linalg.cross(normal, other), dim=1)
    axes = torch.stack((first, torch.linalg.cross(normal, first), normal), 1)
    place = torch.einsum("nij,nj->ni", axes[owner], cloud[:, :3] - scene["plane_point"][owner])

    # Highest and lowest point seen at each spot of a grid over the support: (B, 1, X, Y).
    corner = torch.full((len(normal), 2), torch.inf, device=cloud.device)
    corner = corner.scatter_reduce(0, owner[:, None].expand(-1, 2), place[:, :2], "amin") - 3 * cell
    spot = ((place[:, :2] - corner[owner]) / cell).long()
    size = (len(normal), 1, *(spot.amax(0) + 5).tolist())
    flat = (owner * size[2] + spot[:, 0]) * size[3] + spot[:, 1]
    empty = torch.full((size[0] * size[2] * size[3],), torch.inf, device=cloud.device)
    low = empty.scatter_reduce(0, flat, place[:, 2], "amin").view(size)
    top = -empty.scatter_reduce(0, flat, -place[:, 2], "amin").view(size)
    seen = low.isfinite()

    grow = lambda mask: torch.nn.functional.max_pool2d(mask.float(), 3, stride=1, padding=1) > 0
    outline = ~grow(~grow(seen))  # without pinholes
    rim = outline & grow(~outline)
    inside = outline.float()
    around = lambda value: torch.nn.functional.avg_pool2d(value * inside, 3, stride=1, padding=1) * 9
    count = around(inside).clamp_min(1)

    def spread(value, known):
        """Smooth heights over the outline that agree with the known ones."""
        value = torch.where(known, value, 0.0)
        mean = value.sum((1, 2, 3), keepdim=True) / known.sum((1, 2, 3), keepdim=True).clamp_min(1)
        value = torch.where(known, value, mean)
        for _ in range(4 * max(size[2:])):
            value = torch.where(known, value, around(value) / count)
        return value

    top = around(spread(top, seen)) / count
    widest = spread(low, rim & seen)
    until = torch.where(seen, low, top)  # what lies higher was seen
    bottom = torch.minimum(2 * widest - top, until).clamp_min(0)

    scene_index, _, row, column = outline.nonzero(as_tuple=True)
    bottom, until = bottom[outline], until[outline]
    level = torch.arange(int(((until - bottom).amax() / spacing).ceil().clamp_min(0)) + 1, device=cloud.device)
    height = bottom[:, None] + (level + 0.5) * spacing
    per_axis = max(1, round(cell / spacing))
    step = (torch.arange(per_axis, device=cloud.device) + 0.5) / per_axis
    found, layer = (height < until[:, None]).nonzero(as_tuple=True)
    flat_place = torch.stack((row[found], column[found]), 1)[:, None] + torch.cartesian_prod(step, step)[None]
    owner = scene_index[found]
    flat_place = flat_place * cell + corner[owner][:, None]
    local = torch.cat((flat_place, height[found, layer][:, None, None].expand(-1, per_axis**2, 1)), -1)
    points = scene["plane_point"][owner][:, None] + torch.einsum("nij,nki->nkj", axes[owner], local)
    return torch.cat((points, (owner * SCENE_GAP_M)[:, None, None].expand(-1, per_axis**2, 1)), -1).flatten(0, 1).float()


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
def restore_hidden_volume(points, active, volume, scene: Mapping[str, torch.Tensor], reach: float, samples: int = 2048):
    """Volumes (B, N) with as much material next to a body as elsewhere in the object.

    A hand or gripper hides what it holds from the cameras, so fewer points are seen there and the object would
    be thin, and tear, exactly where it is pulled. Within ``reach`` of a body, the material within ``reach`` of a
    particle is raised to the median over the rest of the object. It is never lowered.
    """
    planes = scene["body_planes"]
    if not planes.shape[1]:
        return volume
    local = torch.einsum("bgji,bngj->bngi", scene["body_rotation"][:, 0], points[:, :, None] - scene["body_position"][:, 0, None])
    distance = (torch.einsum("bngi,bgki->bngk", local, planes[..., :3]) - planes[:, None, ..., 3]).amax(-1)
    used = planes[:, None, :, 0, 3] > -1
    near = active & (distance.masked_fill(~used, torch.inf).amin(-1) < reach)
    rest = active & ~near
    stride = (rest.sum(1, keepdim=True) / samples).ceil().long().clamp_min(1)
    rest &= (rest.cumsum(1) - 1) % stride == 0  # evenly spread, the same on every run
    weight = (volume * active)[..., None]

    def around(chosen):
        """Material around the chosen particles (B, M), NaN for padding, and which particles they are."""
        real, index = chosen.int().topk(int(chosen.sum(1).max()), 1)
        centres = points.gather(1, index[..., None].expand(-1, -1, 3))
        amount = [(torch.cdist(part, points) < reach).to(weight) @ weight for part in centres.split(512, 1)]
        amount = torch.cat(amount, 1)[..., 0] if amount else centres[..., 0]
        return amount.masked_fill(real == 0, torch.nan), index

    if not near.any() or not rest.any():
        return volume
    # The same as nanmedian, which has no deterministic version on the GPU. Sorting puts nan last.
    amount = around(rest)[0]
    middle = ((~amount.isnan()).sum(1, keepdim=True) - 1).clamp_min(0) // 2
    typical = amount.sort(1).values.gather(1, middle)
    amount, index = around(near)
    factor = (typical / amount).nan_to_num(nan=1.0).clamp_min(1.0)
    return volume * torch.ones_like(volume).scatter_reduce(1, index, factor, "amax")


@torch.no_grad()
def fill_particles(points, active, scene: Mapping[str, torch.Tensor], spacing: float = 0.0025,
                   thin_spacing: float | None = None, thin_below: float = 0.025, cell: float = 0.005):
    """Extra particles (B, M, 3) and their mask for observed points (B, N, 3).

    Parts thinner than ``thin_below`` are filled at ``thin_spacing``, the rest at ``spacing``.
    """
    batch = torch.arange(len(points), device=points.device)[:, None].expand(points.shape[:2])
    cloud = torch.cat((points, batch[..., None] * SCENE_GAP_M), -1)[active].float()
    extra = densify(cloud, spacing)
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


GRIP_NEAR_M, GRIP_DEPTH_M = 0.012, 0.008  # how near the pads the object has to be seen, and how far between them it is continued
GRIP_EMPTY = 10  # fewer particles than this between two pads count as none


def seen_between(points: torch.Tensor, turn: torch.Tensor, face: torch.Tensor, pad: torch.Tensor) -> bool:
    """Whether any of the object ``points`` (N, 3) lie between two pads."""
    local, room = (points - face.mean(0)) @ turn[0], (face[1] - face[0]).norm()
    return int(((local[:, :2].abs() <= pad[0, :2]).all(1) & (local[:, 2].abs() <= room / 2)).sum()) >= GRIP_EMPTY


@torch.no_grad()
def between_pads(points: torch.Tensor, turn: torch.Tensor, face: torch.Tensor, pad: torch.Tensor, spacing: float) -> torch.Tensor:
    """Particles (K, 3) that continue the object ``points`` (N, 3) to between two pads that hold it.

    ``turn`` (2, 3, 3), ``face`` (2, 3) and ``pad`` (2, 3) are poses and half sizes of the pads, of which the first counts. What
    fingers hold is hidden by them, so that a thin object ends in front of them in the recording. Every particle near
    the pads is joined by a row of new ones to the nearest place between them: beside the fingers to the height of the
    gap, then into it, never through a finger. Nothing is added where something is seen between the pads.
    """
    half = (pad[0, :2]).float()
    middle, room = face.mean(0), (face[1] - face[0]).norm()
    local = (points - middle) @ turn[0]
    inner = (room / 2 - spacing / 2).clamp_min(0)
    beyond = (local[:, :2].abs() - half).clamp_min(0).norm(dim=1)
    if seen_between(points, turn, face, pad):
        return points[:0]
    start = local[(beyond > 0) & (beyond < GRIP_NEAR_M) & (local[:, 2].abs() < room / 2 + GRIP_NEAR_M)]
    if not len(start):
        return points[:0]
    end = torch.cat((start[:, :2].clamp(-(half - GRIP_DEPTH_M).clamp_min(0), (half - GRIP_DEPTH_M).clamp_min(0)), start[:, 2:].clamp(-inner, inner)), 1)
    # Beside the fingers: at least a particle away from the edge of the pad that is nearest.
    over = start[:, :2].abs() - half
    side = over.argmax(1, keepdim=True)
    edge = start[:, :2].scatter(1, side, (half + spacing)[side[:, 0]][:, None] * start.gather(1, side).sign())
    corner = torch.cat((torch.where(over.amax(1, keepdim=True) < spacing, edge, start[:, :2]), end[:, 2:]), 1)
    new = []
    for one, other in ((start, corner), (corner, end)):
        steps = int(torch.ceil((other - one).norm(dim=1).max() / (0.5 * spacing)))
        row = torch.linspace(0, 1, steps + 1, device=points.device)[1:, None, None]
        new.append((one + row * (other - one)).flatten(0, 1))
    new = torch.cat(new)
    new = new[_one_per_cell(new, spacing)]
    free = torch.cat([torch.cdist(part, local).amin(1) for part in new.split(4096)]) > 0.7 * spacing
    return new[free] @ turn[0].T + middle

"""What a scene consists of besides one object: several of them, told apart by masks, and a table that they lie on."""

from __future__ import annotations

from dataclasses import replace

import torch

from .meeting import Still
from .scene_mpm import Scene

BELOW_M = 0.06  # by which the support plane goes down where the table has points, to catch what falls off its edge
AROUND_M = 0.03  # of table beyond everywhere that an object may be carried


def table_points(scene: Scene, position: torch.Tensor, active: torch.Tensor, spacing_m: float) -> tuple[Still, Scene]:
    """The support plane as points that never move, as far as the objects at ``position`` (B, N, 3) can be carried over it.

    A plane stops the nodes of the grid, which reach out from an object by up to a cell. Points stop its surface.
    Returns them with the scene whose plane lies ``BELOW_M`` deeper. Scenes without a plane get no points.
    """
    normal = scene.plane_normal
    helper = torch.eye(3, device=normal.device)[normal.abs().argmin(1)]
    one = torch.nn.functional.normalize(torch.linalg.cross(normal, helper, dim=-1), dim=-1)
    two = torch.linalg.cross(normal, one, dim=-1)
    used = scene.body_planes[..., 0, 3] > -1
    travel = (scene.body_position - scene.body_position[:, :1]).norm(dim=-1).amax(1) * used
    travel = travel.amax(1) if used.shape[1] else position.new_zeros(len(position))
    rows = []
    for index in range(len(position)):
        if normal[index].norm() < 0.5 or not active[index].any():
            rows.append(position.new_zeros(0, 3))
            continue
        axes = torch.stack((one[index], two[index]))
        flat = (position[index, active[index]].detach() - scene.plane_point[index]) @ axes.T
        room = travel[index] + AROUND_M
        steps = [torch.arange(float(low - room), float(high + room), spacing_m, device=position.device) for low, high in zip(flat.amin(0), flat.amax(0))]
        # Half a width below the plane, where the surface of their balls is.
        rows.append(scene.plane_point[index] + torch.cartesian_prod(*steps) @ axes - 0.5 * spacing_m * normal[index])
    many = max(max(len(row) for row in rows), 1)
    points, there = position.new_zeros(len(rows), many, 3), torch.zeros(len(rows), many, dtype=torch.bool, device=position.device)
    for index, row in enumerate(rows):
        points[index, :len(row)], there[index, :len(row)] = row, True
    lower = replace(scene, plane_point=scene.plane_point - BELOW_M * normal)
    return Still(points, there, spacing_m, normal[:, None].expand(-1, many, -1)), lower


def objects_from_masks(points: torch.Tensor, active: torch.Tensor, masks: torch.Tensor, intrinsics: torch.Tensor, c2w: torch.Tensor, hidden_m: float = 0.01) -> torch.Tensor:
    """Number of the object that each point (B, N, 3) belongs to, by what the views say that see it; -1 for what is not ``active``.

    ``masks`` (B, V, H, W) hold 0 for the background and k + 1 for object k, as SAM 3 tells instances apart, with the same
    numbers in every view. ``intrinsics`` (B, V, 4) are fx, fy, cx, cy. A view has no say about points that lie more than
    ``hidden_m`` behind others, nor where it sees background: the points are known to be of some object. What no view
    tells follows the nearest point that one does.
    """
    batch, views, height, width = masks.shape
    camera = (points[:, None] - c2w[:, :, None, :3, 3]) @ c2w[:, :, :3, :3]
    depth = camera[..., 2]
    at = (camera[..., :2] / depth[..., None].clamp_min(1e-6) * intrinsics[:, :, None, :2] + intrinsics[:, :, None, 2:]).floor().long()
    x, y = at.unbind(-1)
    seen = active[:, None] & (depth > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    pixel = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
    front = depth.new_full((batch, views, height * width), torch.inf).scatter_reduce(2, pixel, depth.masked_fill(~seen, torch.inf), "amin")
    seen &= depth <= front.gather(2, pixel) + hidden_m
    said = masks.long().flatten(2).gather(2, pixel) * seen
    votes = torch.zeros(batch, points.shape[1], int(masks.max()) + 1, device=points.device)
    votes.scatter_add_(2, said.transpose(1, 2), torch.ones_like(said, dtype=votes.dtype).transpose(1, 2))
    votes[..., 0] = 0
    number = votes.argmax(-1) - 1
    told = (votes.amax(-1) > 0) & active
    return follow_nearest(number, told, points, active)


def follow_nearest(number: torch.Tensor, told: torch.Tensor, points: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """``number`` (B, N) where it is ``told``, for the others that of the nearest point where it is; -1 for what is not ``active``."""
    out = torch.where(told, number, -1)
    for index in range(len(points)):
        wanted, source = (active[index] & ~told[index]).nonzero()[:, 0], told[index].nonzero()[:, 0]
        if len(wanted):
            if not len(source):
                raise ValueError("No view tells which object the points of a scene belong to")
            nearest = torch.cat([torch.cdist(part, points[index, source]).argmin(1) for part in points[index, wanted].split(4096)])
            out[index, wanted] = number[index, source[nearest]]
    return out

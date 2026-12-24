"""Seed pixel-aligned MPM Gaussians from the initial observed surface."""

from __future__ import annotations

from typing import Any, Mapping

import torch


def observed_gaussian_seeds(
    batch: Mapping[str, Any],
    observed: torch.Tensor,
    opacity: torch.Tensor,
    count: int,
    match_radius_px: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use initial foreground masks and depths to select and locate Gaussians."""
    dynamic = batch.get("dynamic", {})
    masks = dynamic.get("masks")
    if not isinstance(masks, torch.Tensor):
        raise ValueError("Observed-depth geometry requires first-frame object masks")
    frames = dynamic.get("frame_indices")
    if not isinstance(frames, torch.Tensor) or not batch["input_frame_idx"].eq(frames[:, :1]).all():
        raise ValueError("Observed-depth masks must match the input frame")
    matches = batch["input_camera_idx"][..., None] == batch["test_camera_idx"][:, None]
    if not matches.any(dim=-1).all():
        raise ValueError("Observed-depth geometry requires masks for every input view")
    batch_size, views, _, height, width = batch["input_images"].shape
    area = height * width
    if opacity.shape != (batch_size, views * area):
        raise ValueError("Observed-depth geometry requires one Gaussian per input pixel")

    device = observed.device
    rows = torch.arange(batch_size, device=device)
    mask_views = matches.long().argmax(dim=-1)
    foreground = masks[rows[:, None], 0, mask_views, 0].flatten(2).bool()
    max_pixels = int(foreground.sum(dim=-1).max())
    if not max_pixels:
        raise ValueError("No object pixels in the input views")
    valid_pixels, pixel_indices = foreground.float().topk(max_pixels, dim=-1)
    pixels = torch.stack((pixel_indices % width, pixel_indices // width), dim=-1).float() + 0.5

    c2w = batch["metric"]["input_c2ws"].float()
    origin, rotation = c2w[..., :3, 3], c2w[..., :3, :3]
    intrinsics = batch["input_intr"].float()
    camera_points = (observed[:, None].float() - origin[:, :, None]) @ rotation
    depth = camera_points[..., 2]
    projected = (
        camera_points[..., :2] / depth[..., None].clamp_min(1e-6)
        * intrinsics[:, :, None, :2]
        + intrinsics[:, :, None, 2:]
    )
    visible = (depth > 0) & batch["rollout"]["point_visibility"][:, :1].bool()
    distance = torch.cdist(pixels, projected).masked_fill(~visible[:, :, None], torch.inf)
    closest = distance.amin(dim=-1)
    # Among nearly coincident image points, use the front surface.
    near_ray = distance < closest[..., None] + 0.6
    chosen_depth = depth[:, :, None].masked_fill(~near_ray, torch.inf).amin(dim=-1)
    valid = valid_pixels.bool() & chosen_depth.isfinite()
    rays_xy = (pixels - intrinsics[:, :, None, 2:]) / intrinsics[:, :, None, :2]
    rays = torch.cat((rays_xy, torch.ones_like(rays_xy[..., :1])), dim=-1)
    points = (rays * chosen_depth.masked_fill(~valid, 0)[..., None]) @ rotation.transpose(-1, -2)
    points = (points + origin[:, :, None]).flatten(1, 2)

    indices = (pixel_indices + torch.arange(views, device=device)[None, :, None] * area).flatten(1)
    valid = valid.flatten(1)
    closest = closest.flatten(1).masked_fill(~valid, torch.inf)
    count = min(count, int(valid.sum(dim=-1).min()))
    if not count:
        raise ValueError("Each scene needs foreground pixels with observed depth")
    nearby = valid & (closest < match_radius_px)
    nearest = closest.topk(count, largest=False).indices
    enough = nearby.sum(dim=-1, keepdim=True) >= count
    eligible = torch.where(enough, nearby, torch.zeros_like(valid).scatter(1, nearest, True))

    # Cover the measured 3D surface rather than spending the budget on a dense pixel patch.
    current = opacity.gather(1, indices).masked_fill(~eligible, -torch.inf).argmax(dim=-1)
    minimum = closest.new_full(closest.shape, torch.inf)
    selected = []
    for _ in range(count):
        selected.append(current)
        delta = (points - points[rows, current][:, None]).square().sum(dim=-1)
        minimum = torch.minimum(minimum, delta)
        minimum[rows, current] = -torch.inf
        current = minimum.masked_fill(~eligible, -torch.inf).argmax(dim=-1)
    selected = torch.stack(selected, dim=1)
    return indices.gather(1, selected), points[rows[:, None], selected]

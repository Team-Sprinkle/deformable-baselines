"""Controller tracks from interleaved Deform360 gripper taxels."""

import torch


DEFORM360_PADDED_POINT_M = 1000.0
EMPM_CONTACT_HALF_WIDTH = 0.015


def deform360_table_point(y_m: float, coordinate_scale_m: float, grid_spacing: float) -> tuple[float, float, float]:
    """Voxelize the +Y support plane on the nearest EMPM grid layer."""
    level = 0.5 + y_m / coordinate_scale_m
    node = round(level / grid_spacing) * grid_spacing
    # Native sticky contact uses a strict below-plane comparison.
    return (0.0, node + grid_spacing * 1e-4, 0.0)


def _jaw_taxel_indices(point_count: int, points_per_gripper: int, device) -> torch.Tensor:
    if points_per_gripper < 2 or points_per_gripper % 2 or not point_count or point_count % points_per_gripper:
        raise ValueError("Deform360 requires complete interleaved gripper taxel blocks")
    grippers = point_count // points_per_gripper
    return torch.arange(point_count, device=device).reshape(
        grippers, points_per_gripper // 2, 2
    ).transpose(1, 2).reshape(2 * grippers, -1)


def deform360_jaw_taxels(controllers: torch.Tensor, points_per_gripper: int = 768) -> torch.Tensor:
    """Unpack the original interleaved taxels into one surface per jaw."""
    indices = _jaw_taxel_indices(controllers.shape[-2], points_per_gripper, controllers.device)
    return controllers[..., indices, :]


def jaw_contact_mask(jaw_taxels: torch.Tensor, particles: torch.Tensor, distance: float) -> torch.Tensor:
    """Check measured jaw surfaces against the *current simulated* particles."""
    batch, jaws, _, _ = jaw_taxels.shape
    gaps = torch.cdist(
        jaw_taxels.flatten(1, 2), particles, compute_mode="donot_use_mm_for_euclid_dist"
    ).amin(dim=-1)
    return gaps.reshape(batch, jaws, -1).amin(dim=-1) <= distance


def deform360_jaw_tracks(
    controllers: torch.Tensor,
    initial_objects: torch.Tensor,
    points_per_gripper: int = 768,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the closest initial taxel on each jaw and follow its trajectory."""
    batch, frames, point_count, _ = controllers.shape
    distance, closest_object = torch.cdist(controllers[:, 0], initial_objects).min(dim=-1)
    taxel_indices = _jaw_taxel_indices(point_count, points_per_gripper, controllers.device)
    jaw_distances = distance[:, taxel_indices]
    jaw_index = jaw_distances.argmin(dim=-1, keepdim=True)
    selected = taxel_indices.expand(batch, -1, -1).gather(-1, jaw_index).squeeze(-1)
    tracks = controllers.gather(2, selected[:, None, :, None].expand(-1, frames, -1, 3))
    anchors = initial_objects.gather(
        1, closest_object.gather(1, selected)[..., None].expand(-1, -1, 3)
    )
    return tracks, anchors, distance.gather(1, selected)

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from joint_training.loss_components import (
    ChamferTrajectoryLoss,
    DynamicRenderingLoss,
    DynamicLPIPSLoss,
    DynamicLPIPSLossConfig,
    PhysicsLabelLoss,
    TrackedTrajectoryLoss,
    TrackedTrajectoryLossConfig,
)
from joint_training.losses import UnifiedTrainingLoss


def _backend() -> dict:
    return {
        "gaussians": {"xyz": torch.zeros(1, 2, 3, requires_grad=True)},
        "phys_logits": torch.zeros(1, 14, requires_grad=True),
        "E_mu": torch.zeros(1, requires_grad=True),
        "E_var": torch.ones(1, requires_grad=True),
        "nu_mu": torch.zeros(1, requires_grad=True),
        "nu_var": torch.ones(1, requires_grad=True),
    }


def _trajectory_batch() -> dict:
    return {
        "supervision": {
            "has_trajectory": torch.tensor([True]),
            "has_physics_label": torch.tensor([False]),
        },
        "rollout": {
            "object_points_m": torch.zeros(1, 2, 2, 3),
            "point_visibility": torch.ones(1, 2, 2, dtype=torch.bool),
            "motion_valid": torch.ones(1, 2, 2, dtype=torch.bool),
        },
    }


def test_tracked_trajectory_component() -> None:
    batch = _trajectory_batch()
    output = {
        "object_points_m": torch.ones(1, 2, 1, 3),
        "tracked_object_points_m": torch.ones(1, 2, 2, 3),
    }
    loss = TrackedTrajectoryLoss()(_backend(), output, batch)["trajectory_loss"]
    assert loss.item() == pytest.approx(math.sqrt(3.0))


def test_tracked_trajectory_can_be_normalized_by_observed_motion() -> None:
    batch = _trajectory_batch()
    target = batch["rollout"]["object_points_m"]
    target[:, 1, :, 0] = 2.0
    output = {
        "object_points_m": target + 1.0,
        "tracked_object_points_m": target + 1.0,
    }
    component = TrackedTrajectoryLoss(
        TrackedTrajectoryLossConfig(normalize_by_target_motion=True)
    )
    loss = component(_backend(), output, batch)["trajectory_loss"]
    assert loss.item() == pytest.approx(math.sqrt(3.0) / 2.0)


def test_chamfer_component_supports_different_point_counts() -> None:
    batch = _trajectory_batch()
    output = {"object_points_m": torch.ones(1, 2, 1, 3)}
    loss = ChamferTrajectoryLoss()(_backend(), output, batch)["chamfer_loss"]
    assert loss.item() == pytest.approx(2.0 * math.sqrt(3.0))


def test_dynamic_rendering_component() -> None:
    batch = _trajectory_batch()
    target = torch.cat(
        [torch.zeros(1, 2, 1, 3, 4, 4), torch.ones(1, 2, 1, 1, 4, 4)],
        dim=3,
    )
    batch["dynamic"] = {"images": target}
    rendered = target.clone()
    losses = DynamicRenderingLoss()(
        _backend(), {"renderings": rendered}, batch
    )
    assert losses["dynamic_rendering_loss"].item() == 0.0
    assert losses["dynamic_opacity_loss"].item() == 0.0


def test_masked_rendering_ignores_background_rgb_and_supervises_opacity() -> None:
    batch = _trajectory_batch()
    target = torch.zeros(1, 2, 1, 4, 4, 4)
    target[..., 3:4, :, :] = 1.0  # synthetic image alpha must be ignored
    mask = torch.zeros(1, 2, 1, 1, 4, 4)
    mask[..., 1:3, 1:3] = 1.0
    batch["dynamic"] = {"images": target, "masks": mask}
    rendered = torch.ones_like(target)
    rendered[..., :3, 1:3, 1:3] = 0.0
    rendered[..., 3:4, :, :] = mask
    losses = DynamicRenderingLoss()(
        _backend(), {"renderings": rendered}, batch
    )
    assert losses["dynamic_rendering_loss"].item() == 0.0
    assert losses["dynamic_opacity_loss"].item() == 0.0


def test_rgb_only_rendering_does_not_invent_opacity_target() -> None:
    batch = _trajectory_batch()
    target = torch.zeros(1, 2, 1, 4, 4, 4)
    batch["dynamic"] = {"images": target}
    rendered = torch.ones_like(target)
    losses = DynamicRenderingLoss()(
        _backend(), {"renderings": rendered}, batch
    )
    assert losses["dynamic_opacity_loss"].item() == 0.0


def test_disabled_lpips_component_is_zero_without_weights() -> None:
    loss = DynamicLPIPSLoss(DynamicLPIPSLossConfig(enabled=False))
    value = loss(_backend(), None, {})["dynamic_lpips_loss"]
    assert value.item() == 0.0


def test_physics_label_component_masks_labels() -> None:
    batch = {
        "supervision": {"has_physics_label": torch.tensor([True])},
        "physical_class": torch.tensor([4]),
        "E": torch.tensor([0.5]),
        "nu": torch.tensor([-0.25]),
    }
    losses = PhysicsLabelLoss()(_backend(), None, batch)
    assert losses["material_loss"].item() > 0
    assert losses["E_loss"].item() > 0
    assert losses["nu_loss"].item() > 0


class _ConstantLoss(nn.Module):
    def __init__(self, name: str, value: float):
        super().__init__()
        self.name = name
        self.value = value

    def forward(self, backend_output, mpm_output, batch):
        del mpm_output, batch
        zero = backend_output["gaussians"]["xyz"].sum() * 0.0
        return {self.name: zero + self.value}


def test_unified_loss_only_composes_components_and_weights() -> None:
    loss = UnifiedTrainingLoss(
        components={
            "first": _ConstantLoss("first_loss", 2.0),
            "second": _ConstantLoss("second_loss", 3.0),
        },
        weights={"first_loss": 10.0, "second_loss": 0.5},
    )
    values = loss(_backend(), None, {})
    assert values["total_loss"].item() == pytest.approx(21.5)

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


def test_chamfer_excludes_inactive_mpm_slots_in_both_directions() -> None:
    batch = _trajectory_batch()
    points = torch.ones(1, 2, 2, 3)
    points[:, :, 1] = 0.0
    points.requires_grad_()
    output = {"object_points_m": points, "object_point_mask": torch.tensor([[True, False]])}

    loss = ChamferTrajectoryLoss()(_backend(), output, batch)["chamfer_loss"]
    assert loss.item() == pytest.approx(2.0 * math.sqrt(3.0))
    loss.backward()
    assert torch.count_nonzero(points.grad[:, :, 0]) > 0
    assert torch.count_nonzero(points.grad[:, :, 1]) == 0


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


def test_chamfer_matches_the_dense_definition_and_its_gradient() -> None:
    generator = torch.Generator().manual_seed(0)
    predicted = torch.rand(2, 3, 40, 3, generator=generator).requires_grad_()
    target = torch.rand(2, 3, 50, 3, generator=generator)
    visible = torch.rand(2, 3, 50, generator=generator) > 0.3
    active = torch.rand(2, 40, generator=generator) > 0.2
    loss = ChamferTrajectoryLoss()({"gaussians": {"xyz": predicted}}, {
        "object_points_m": predicted, "target_object_points_m": target, "target_visibility": visible,
        "target_motion_valid": visible, "object_point_mask": active,
    }, {
        "supervision": {"has_trajectory": True}, "rollout": {"point_visibility": visible, "motion_valid": visible},
    })["chamfer_loss"]
    mask, seen = active[:, None].expand(-1, 3, -1).flatten(0, 1), visible.flatten(0, 1)
    dense = torch.cdist(predicted.flatten(0, 1), target.flatten(0, 1), compute_mode="donot_use_mm_for_euclid_dist")
    forward = (dense.masked_fill(~seen[:, None], torch.inf).amin(2) * mask).sum(1) / mask.sum(1)
    back = dense.masked_fill(~mask[..., None], torch.inf).amin(1).masked_fill(~seen, 0).sum(1) / seen.sum(1)
    expected = (forward + back).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(*(torch.autograd.grad(value, predicted)[0] for value in (loss, expected)))


def test_pieces_give_the_same_mean_and_gradient_as_all_images_at_once() -> None:
    from joint_training.loss_components import _MeanInPieces

    torch.manual_seed(0)
    network = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.Tanh(), torch.nn.Conv2d(4, 1, 3)).double()
    metric = lambda a, b: (network(a) - network(b)).square().mean((1, 2, 3), keepdim=True)
    target = torch.rand(7, 3, 9, 9, dtype=torch.double)
    images = torch.rand(7, 3, 9, 9, dtype=torch.double, requires_grad=True)
    whole = metric(images, target).mean()
    wanted = torch.autograd.grad(3 * whole, images)[0]
    pieces = _MeanInPieces.apply(images, target, metric, 3)
    assert abs(pieces.item() - whole.item()) < 1e-6
    assert torch.allclose(torch.autograd.grad(3 * pieces, images)[0], wanted)
    assert not _MeanInPieces.apply(images.detach(), target, metric, 3).requires_grad


def test_a_batch_gives_the_mean_of_its_objects_alone() -> None:
    from joint_training.loss_components import (
        ChamferTrajectoryLoss, ChamferTrajectoryLossConfig, DynamicRenderingLoss, TrackedTrajectoryLoss, TrackedTrajectoryLossConfig,
    )

    generator = torch.Generator().manual_seed(1)
    make = lambda *shape: torch.rand(*shape, generator=generator)
    size = torch.tensor([0.1, 1.0, 5.0]).view(3, 1, 1, 1)
    target, predicted = size * make(3, 4, 20, 3), size * make(3, 4, 20, 3)
    seen = make(3, 4, 20) > 0.3
    images, masks, drawn = make(3, 4, 2, 4, 8, 8), (make(3, 4, 2, 1, 8, 8) > 0.6).float(), make(3, 4, 2, 4, 8, 8)
    parts = (TrackedTrajectoryLoss(TrackedTrajectoryLossConfig(normalize_by_target_motion=True)),
             ChamferTrajectoryLoss(ChamferTrajectoryLossConfig(normalize_by_object_scale=True)), DynamicRenderingLoss())

    def losses(which):
        output = {"object_points_m": predicted[which], "target_object_points_m": target[which],
                  "target_visibility": seen[which], "target_motion_valid": seen[which], "renderings": drawn[which]}
        batch = {"supervision": {"has_trajectory": True}, "dynamic": {"images": images[which], "masks": masks[which]},
                 "rollout": {"point_visibility": seen[which], "motion_valid": seen[which]}}
        return {name: value for part in parts for name, value in part({}, output, batch).items()}

    whole, alone = losses(slice(None)), [losses(slice(k, k + 1)) for k in range(3)]
    for name in whole:
        assert abs(whole[name].item() - sum(one[name].item() for one in alone) / 3) < 1e-5, name


def test_lpips_compares_the_chosen_cameras_and_drops_out_only_when_asked() -> None:
    drawn = torch.rand(1, 2, 4, 4, 8, 8, requires_grad=True)
    batch = {"dynamic": {"images": torch.rand(1, 2, 4, 4, 8, 8), "masks": torch.ones(1, 2, 4, 1, 8, 8)}}
    for cameras, wanted in ((1, [0]), (2, [0, 2]), (4, [0, 1, 2, 3]), (9, [0, 1, 2, 3])):
        loss = DynamicLPIPSLoss(DynamicLPIPSLossConfig(enabled=False, cameras=cameras))
        assert loss._chosen_views(4) == wanted
        object.__setattr__(loss.config, "enabled", True)
        loss.metric = torch.nn.Sequential(torch.nn.Dropout(0.5))
        network = loss.metric
        network.forward = lambda a, b: (network[0](a) - network[0](b)).square().mean((1, 2, 3), keepdim=True)
        loss.train()
        assert loss.training and not network.training and not network[0].training
        object.__setattr__(loss.config, "dropout", True)
        assert loss.train() is loss and network[0].training
        assert not loss.eval().metric[0].training
        object.__setattr__(loss.config, "dropout", False)
        loss.train()
        value = loss(_backend(), {"renderings": drawn}, batch)["dynamic_lpips_loss"]
        slope = torch.autograd.grad(value, drawn)[0]
        assert [view for view in range(4) if slope[:, :, view].any()] == wanted
    with pytest.raises(ValueError):
        DynamicLPIPSLoss(DynamicLPIPSLossConfig(cameras=0))


def test_material_loss_follows_its_formula() -> None:
    import math
    from joint_training.loss_components import MaterialRegularityLoss, MaterialRegularityLossConfig

    x = torch.arange(200) * 0.001
    points = torch.stack((x, torch.zeros(200), torch.zeros(200)), -1)[None].repeat(2, 1, 1)
    mask = torch.ones(2, 200, dtype=torch.bool)
    mask[1, 150:] = False
    loss = MaterialRegularityLoss(MaterialRegularityLossConfig(E_mpa=0.2, nu=0.3))
    usual = torch.full((2, 200), math.log(2e5))

    def value(log_E, nu=None):
        output = {"material_points_m": points, "material_point_mask": mask, "material_log_E": log_E, "object_points_m": points[:, None]}
        if nu is not None:
            output["material_nu"] = nu
        out = loss({}, output, {})
        return out["material_neighbour_loss"], out["material_size_loss"]

    assert [part.item() for part in value(usual, torch.full((2, 200), 0.3))] == pytest.approx([0.0, 0.0], abs=1e-6)
    apart, size = value(usual + math.log(10.0))  # a decade stiffer everywhere
    assert apart.item() == pytest.approx(0.0, abs=1e-6) and size.item() == pytest.approx(1.0, rel=1e-4)
    # ln E rises by 1 in 4 cm
    assert value(usual + x / 0.04)[0].item() == pytest.approx(1.0, abs=0.1)
    # one step costs about what the same rise costs when spread over the whole length
    step, slope = (value(usual + 3 * shape)[0].item() for shape in ((x > 0.1).float(), x / x.max()))
    assert step == pytest.approx(slope, rel=0.5)
    assert value(usual, torch.full((2, 200), 0.4))[1].item() == pytest.approx(1.0, rel=1e-4)
    wild = usual.clone()
    wild[1, 150:] = 99.0  # padding
    assert [part.item() for part in value(wild)] == pytest.approx([0.0, 0.0], abs=1e-6)
    log_E = (usual + torch.randn(2, 200)).requires_grad_()
    sum(value(log_E)).backward()
    assert log_E.grad.isfinite().all() and not log_E.grad[1, 150:].any()
    nothing = loss({}, {"object_points_m": points[:, None]}, {})
    assert nothing["material_neighbour_loss"] == 0 and nothing["material_size_loss"] == 0

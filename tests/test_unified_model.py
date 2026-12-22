from __future__ import annotations

import torch
from torch import nn

from joint_training import UnifiedPhysGMModel


class _DummyPhysGM(nn.Module):
    def __init__(self):
        super().__init__()
        self.render_value = nn.Parameter(torch.tensor(0.25))
        self.received_test_images = False

    def forward(self, inputs):
        self.received_test_images = "test_images" in inputs
        target_shape = (
            inputs["input_images"].shape[0],
            inputs["test_c2ws"].shape[1],
            4,
            inputs["input_images"].shape[-2],
            inputs["input_images"].shape[-1],
        )
        renderings = self.render_value.expand(target_shape)
        batch_size = target_shape[0]
        return {
            "renderings": renderings,
            "gaussians": {"xyz": torch.zeros(batch_size, 4, 3)},
            "phys_logits": torch.zeros(batch_size, 14),
            "E_mu": torch.zeros(batch_size),
            "E_var": torch.ones(batch_size),
            "nu_mu": torch.zeros(batch_size),
            "nu_var": torch.ones(batch_size),
        }


def _batch(*, has_physics_label: bool, has_trajectory: bool = False):
    batch_size, input_views, target_views, height, width = 1, 2, 3, 8, 8
    identity_input = torch.eye(4).repeat(batch_size, input_views, 1, 1)
    identity_target = torch.eye(4).repeat(batch_size, target_views, 1, 1)
    images = torch.ones(batch_size, input_views, 4, height, width)
    targets = torch.ones(batch_size, target_views, 4, height, width)
    return {
        "dataset_name": ["physassets" if has_physics_label else "deform360"],
        "input_images": images,
        "input_intr": torch.ones(batch_size, input_views, 4),
        "input_c2ws": identity_input,
        "test_images": targets,
        "test_intr": torch.ones(batch_size, target_views, 4),
        "test_c2ws": identity_target,
        "pos_avg_inv": torch.eye(4).repeat(batch_size, 1, 1),
        "scene_scale": torch.ones(batch_size),
        "physical_class": torch.tensor([4]),
        "E": torch.tensor([0.5]),
        "nu": torch.tensor([-0.25]),
        "supervision": {
            "has_rendering": torch.tensor([True]),
            "has_physics_label": torch.tensor([has_physics_label]),
            "has_trajectory": torch.tensor([has_trajectory]),
        },
    }


def test_wrapper_withholds_targets_and_routes_physics_labels() -> None:
    backbone = _DummyPhysGM()
    wrapper = UnifiedPhysGMModel(backbone)
    output = wrapper(_batch(has_physics_label=True))
    assert backbone.received_test_images is False
    assert output["simulation"] is None
    assert output["loss"]["material_loss"].item() > 0
    assert output["loss"]["E_loss"].item() > 0
    output["loss"]["total_loss"].backward()
    assert backbone.render_value.grad is not None


def test_wrapper_masks_placeholder_physics_targets() -> None:
    wrapper = UnifiedPhysGMModel(_DummyPhysGM())
    output = wrapper(_batch(has_physics_label=False))
    assert output["loss"]["material_loss"].item() == 0.0
    assert output["loss"]["E_loss"].item() == 0.0
    assert output["loss"]["nu_loss"].item() == 0.0


class _DummySimulator(nn.Module):
    def forward(self, physgm_output, batch):
        return {"received": physgm_output["gaussians"]["xyz"].shape[0]}


def test_wrapper_calls_simulator_only_for_trajectory_batches() -> None:
    wrapper = UnifiedPhysGMModel(_DummyPhysGM(), simulator=_DummySimulator())
    without_trajectory = wrapper(_batch(has_physics_label=False), compute_loss=False)
    assert without_trajectory["simulation"] is None
    with_trajectory = wrapper(
        _batch(has_physics_label=False, has_trajectory=True), compute_loss=False
    )
    assert with_trajectory["simulation"] == {"received": 1}

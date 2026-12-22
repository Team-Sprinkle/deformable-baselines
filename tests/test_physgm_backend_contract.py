from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from joint_training.backends import PhysGMBackend


class _ContractPhysGM(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Parameter(torch.tensor(0.25))
        self.dinov3_extractor = SimpleNamespace(model=nn.Dropout())
        self.last_inputs = None

    def forward(self, inputs):
        self.last_inputs = inputs
        batch = inputs["input_images"].shape[0]
        return {
            "gaussians": {"xyz": self.head.expand(batch, 2, 3)},
            "phys_logits": torch.zeros(batch, 14),
            "E_mu": self.head.expand(batch),
            "E_var": torch.ones(batch),
            "nu_mu": self.head.expand(batch),
            "nu_var": torch.ones(batch),
        }


def _batch(input_views: int):
    batch, target_views = 1, 2
    return {
        "input_images": torch.zeros(batch, input_views, 4, 8, 8),
        "input_intr": torch.ones(batch, input_views, 4),
        "input_c2ws": torch.eye(4).repeat(batch, input_views, 1, 1),
        "test_images": torch.zeros(batch, target_views, 4, 8, 8),
        "test_intr": torch.ones(batch, target_views, 4),
        "test_c2ws": torch.eye(4).repeat(batch, target_views, 1, 1),
        "pos_avg_inv": torch.eye(4).repeat(batch, 1, 1),
        "scene_scale": torch.ones(batch),
        "physical_class": torch.zeros(batch, dtype=torch.long),
        "E": torch.zeros(batch),
        "nu": torch.zeros(batch),
    }


def test_physgm_backend_supports_one_and_four_views() -> None:
    for views in (1, 4):
        model = _ContractPhysGM()
        backend = PhysGMBackend(model)
        output = backend(_batch(views))
        assert output["gaussians"]["xyz"].shape == (1, 2, 3)
        assert model.last_inputs["input_images"].shape[1] == views
        assert "test_images" not in model.last_inputs
        assert "test_c2ws" in model.last_inputs


def test_physgm_backend_keeps_dino_in_eval_during_training() -> None:
    model = _ContractPhysGM()
    backend = PhysGMBackend(model)
    backend.train(True)
    assert backend.training
    assert not model.dinov3_extractor.model.training


def test_physgm_backend_gradients_reach_heads() -> None:
    model = _ContractPhysGM()
    output = PhysGMBackend(model)(_batch(4))
    (output["gaussians"]["xyz"].mean() + output["E_mu"].mean()).backward()
    assert model.head.grad is not None and model.head.grad > 0

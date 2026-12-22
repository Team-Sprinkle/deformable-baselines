from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from joint_training.model_wrapper import UnifiedModelWrapper


class RecordingBackend(nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls
        self.geometry = nn.Parameter(torch.tensor(0.2))
        self.physics = nn.Parameter(torch.tensor(0.3))
        self.frozen = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, batch):
        self.calls.append("backend")
        batch_size = batch["input_images"].shape[0]
        xyz = self.geometry.expand(batch_size, 2, 3)
        return {
            "gaussians": {
                "xyz": xyz,
                "feature": torch.zeros(batch_size, 2, 1, 3),
                "scale": torch.zeros(batch_size, 2, 3),
                "rotation": torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(
                    batch_size, 2, 4
                ),
                "opacity": torch.zeros(batch_size, 2, 1),
            },
            "phys_logits": torch.zeros(batch_size, 14),
            "E_mu": self.physics.expand(batch_size),
            "E_var": torch.ones(batch_size),
            "nu_mu": self.physics.expand(batch_size),
            "nu_var": torch.ones(batch_size),
        }


class RecordingMPM(nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def forward(self, backend, batch):
        self.calls.append("mpm")
        target = batch["rollout"]["object_points_m"]
        tracked = target + backend["E_mu"].view(-1, 1, 1, 1)
        xyz = backend["gaussians"]["xyz"].unsqueeze(1).expand(-1, 2, -1, -1)
        covariance = torch.eye(3).expand(xyz.shape[0], 2, 2, 3, 3)
        return {
            "object_points_m": xyz,
            "tracked_object_points_m": tracked,
            "E_pa": torch.ones(xyz.shape[0]) * 1e5,
            "nu": torch.ones(xyz.shape[0]) * 0.3,
            "deformed_gaussians": {
                "xyz": xyz,
                "covariance": covariance,
                "feature": backend["gaussians"]["feature"],
                "opacity": backend["gaussians"]["opacity"],
            },
        }


class RecordingRenderer(nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def forward(self, backend, mpm, batch):
        self.calls.append("renderer")
        target = batch["dynamic"]["images"]
        value = mpm["deformed_gaussians"]["xyz"].mean()
        rgb = value.expand(*target.shape[:-3], 3, *target.shape[-2:])
        alpha = torch.ones_like(target[..., 3:4, :, :])
        return torch.cat([rgb, alpha], dim=-3)


class RecordingLoss(nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def forward(self, backend, mpm, batch):
        self.calls.append("loss")
        if mpm is None:
            total = backend["E_mu"].mean()
        else:
            total = (
                mpm["tracked_object_points_m"].mean()
                + mpm["renderings"].mean()
            )
        return {"total_loss": total}


class NeverCalled(nn.Module):
    def forward(self, *_args, **_kwargs):
        raise AssertionError("This module must not be called")


def _dynamic_batch():
    return {
        "dataset_name": ["deform360"],
        "input_images": torch.zeros(1, 2, 4, 4, 4),
        "supervision": {
            "has_trajectory": torch.tensor([True]),
            "has_physics_label": torch.tensor([False]),
        },
        "rollout": {"object_points_m": torch.zeros(1, 2, 2, 3)},
        "dynamic": {"images": torch.zeros(1, 2, 1, 4, 4, 4)},
    }


def test_wrapper_calls_modules_in_pipeline_order() -> None:
    calls = []
    model = UnifiedModelWrapper(
        RecordingBackend(calls),
        mpm=RecordingMPM(calls),
        dynamic_renderer=RecordingRenderer(calls),
        loss_module=RecordingLoss(calls),
    )
    model(_dynamic_batch())
    assert calls == ["backend", "mpm", "renderer", "loss"]


def test_label_only_batch_skips_mpm_and_renderer() -> None:
    calls = []
    model = UnifiedModelWrapper(
        RecordingBackend(calls),
        mpm=NeverCalled(),
        dynamic_renderer=NeverCalled(),
        loss_module=RecordingLoss(calls),
    )
    batch = _dynamic_batch()
    batch.pop("dynamic")
    batch["supervision"]["has_trajectory"] = torch.tensor([False])
    output = model(batch)
    assert calls == ["backend", "loss"]
    assert output["mpm"] is None


def test_compute_loss_false_skips_loss_module() -> None:
    calls = []
    model = UnifiedModelWrapper(
        RecordingBackend(calls),
        mpm=RecordingMPM(calls),
        dynamic_renderer=RecordingRenderer(calls),
        loss_module=NeverCalled(),
    )
    output = model(_dynamic_batch(), compute_loss=False)
    assert calls == ["backend", "mpm", "renderer"]
    assert output["loss"] is None


def test_dynamic_losses_route_to_geometry_and_physics_but_not_frozen() -> None:
    calls = []
    backend = RecordingBackend(calls)
    model = UnifiedModelWrapper(
        backend,
        mpm=RecordingMPM(calls),
        dynamic_renderer=RecordingRenderer(calls),
        loss_module=RecordingLoss(calls),
    )
    output = model(_dynamic_batch())
    output["loss"]["total_loss"].backward()
    assert backend.geometry.grad is not None and backend.geometry.grad != 0
    assert backend.physics.grad is not None and backend.physics.grad != 0
    assert backend.frozen.grad is None


def test_repeated_forward_does_not_reuse_mpm_output_state() -> None:
    calls = []
    model = UnifiedModelWrapper(
        RecordingBackend(calls),
        mpm=RecordingMPM(calls),
        dynamic_renderer=RecordingRenderer(calls),
        loss_module=RecordingLoss(calls),
    )
    first = model(_dynamic_batch())["mpm"]["object_points_m"].detach().clone()
    second = model(_dynamic_batch())["mpm"]["object_points_m"].detach().clone()
    torch.testing.assert_close(first, second)
    assert first.data_ptr() != second.data_ptr()


def test_wrapper_state_dict_roundtrip_preserves_output() -> None:
    calls = []
    model = UnifiedModelWrapper(
        RecordingBackend(calls),
        mpm=RecordingMPM(calls),
        dynamic_renderer=RecordingRenderer(calls),
        loss_module=RecordingLoss(calls),
    )
    expected = model(_dynamic_batch())["loss"]["total_loss"].detach()
    state = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        model.backend.geometry.add_(1.0)
    assert not torch.allclose(model(_dynamic_batch())["loss"]["total_loss"], expected)
    model.load_state_dict(state)
    torch.testing.assert_close(
        model(_dynamic_batch())["loss"]["total_loss"], expected
    )


def test_wrapper_rejects_non_mapping_mpm_output() -> None:
    class InvalidMPM(nn.Module):
        def forward(self, *_args):
            return torch.zeros(1)

    calls = []
    model = UnifiedModelWrapper(
        RecordingBackend(calls),
        mpm=InvalidMPM(),
        loss_module=RecordingLoss(calls),
    )
    with pytest.raises(TypeError, match="must return a mapping"):
        model(_dynamic_batch())

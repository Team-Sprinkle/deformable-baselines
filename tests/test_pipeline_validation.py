from __future__ import annotations

import pytest
import torch
from torch import nn

from joint_training.validation import PipelineValidator


def test_validator_rejects_nan_batch() -> None:
    validator = PipelineValidator()
    batch = {"input_images": torch.tensor([float("nan")])}
    with pytest.raises(RuntimeError, match="NaN"):
        validator.validate_batch(batch)


def test_validator_accepts_reasonable_module_outputs() -> None:
    validator = PipelineValidator()
    perception = {
        "gaussians": {"xyz": torch.zeros(1, 4, 3)},
        "phys_logits": torch.zeros(1, 14),
        "E_mu": torch.zeros(1),
        "E_var": torch.ones(1),
        "nu_mu": torch.zeros(1),
        "nu_var": torch.ones(1),
    }
    assert validator.validate_perception(perception)["gaussian_count"] == 4
    mpm = {
        "object_points_m": torch.zeros(1, 2, 4, 3),
        "E_pa": torch.tensor([1e5]),
        "nu": torch.tensor([0.3]),
        "deformation_gradients_model": torch.eye(3).repeat(1, 2, 4, 1, 1),
        "deformed_gaussians": {
            "covariance": torch.eye(3).repeat(1, 2, 4, 1, 1)
        },
    }
    metrics = validator.validate_mpm(mpm)
    assert metrics["detF_min"] == pytest.approx(1.0)
    rendered = torch.rand(1, 2, 1, 4, 8, 8)
    assert validator.validate_rendering(rendered)["render_max"] <= 1.0
    assert validator.validate_loss({"total_loss": torch.tensor(1.0)})


def test_validator_checks_gradient_and_optimizer_update() -> None:
    validator = PipelineValidator()
    model = nn.Linear(2, 1)
    loss = model(torch.ones(1, 2)).square().mean()
    loss.backward()
    assert validator.validate_gradients(model)["validated_grad_norm"] > 0
    before = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(0.1)
    assert validator.validate_optimizer_update(before, model.weight)[
        "parameter_update_norm"
    ] > 0


def test_validator_rejects_nonpositive_physics_variance() -> None:
    validator = PipelineValidator()
    output = {
        "gaussians": {"xyz": torch.zeros(1, 4, 3)},
        "phys_logits": torch.zeros(1, 14),
        "E_mu": torch.zeros(1),
        "E_var": torch.zeros(1),
        "nu_mu": torch.zeros(1),
        "nu_var": torch.ones(1),
    }
    with pytest.raises(RuntimeError, match="variance"):
        validator.validate_perception(output)


def test_validator_rejects_inverted_deformation() -> None:
    validator = PipelineValidator()
    deformation = torch.eye(3).repeat(1, 2, 4, 1, 1)
    deformation[..., 0, 0] = -1.0
    output = {
        "object_points_m": torch.zeros(1, 2, 4, 3),
        "E_pa": torch.tensor([1e5]),
        "nu": torch.tensor([0.3]),
        "deformation_gradients_model": deformation,
    }
    with pytest.raises(RuntimeError, match="non-positive"):
        validator.validate_mpm(output)


def test_validator_rejects_non_psd_covariance() -> None:
    validator = PipelineValidator()
    covariance = torch.eye(3).repeat(1, 2, 4, 1, 1)
    covariance[..., 0, 0] = -1.0
    output = {
        "object_points_m": torch.zeros(1, 2, 4, 3),
        "E_pa": torch.tensor([1e5]),
        "nu": torch.tensor([0.3]),
        "deformed_gaussians": {"covariance": covariance},
    }
    with pytest.raises(RuntimeError, match="not PSD"):
        validator.validate_mpm(output)


def test_validator_rejects_constant_render_and_negative_loss() -> None:
    validator = PipelineValidator()
    with pytest.raises(RuntimeError, match="constant"):
        validator.validate_rendering(torch.zeros(1, 2, 1, 4, 8, 8))
    with pytest.raises(RuntimeError, match="negative"):
        validator.validate_loss({"total_loss": torch.tensor(-1.0)})


def test_validator_rejects_missing_optimizer_update() -> None:
    validator = PipelineValidator()
    parameter = torch.ones(4)
    with pytest.raises(RuntimeError, match="did not update"):
        validator.validate_optimizer_update(parameter, parameter.clone())


def test_validator_rejects_exploding_gradient() -> None:
    validator = PipelineValidator()
    model = nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.full_like(model.weight, 1e6)
    with pytest.raises(RuntimeError, match="unreasonably large"):
        validator.validate_gradients(model)

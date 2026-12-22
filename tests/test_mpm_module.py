from __future__ import annotations

import pytest
import torch

from joint_training.empm_simulator import (
    EMPMDifferentiableSimulator,
    EMPMSimulatorConfig,
)


def _gaussian_backend():
    return {
        "gaussians": {
            "xyz": torch.tensor(
                [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]
            ),
            "scale": torch.log(
                torch.tensor([[[1.0, 2.0, 3.0]]]).expand(1, 3, 3)
            ).requires_grad_(),
            "rotation": torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 3, 4),
            "feature": torch.zeros(1, 3, 1, 3),
            "opacity": torch.tensor([[[0.1], [0.9], [0.5]]]),
        }
    }


def test_known_deformation_transports_covariance_exactly() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(covariance_epsilon=1e-6)
    )
    backend = _gaussian_backend()
    deformation = torch.diag(torch.tensor([2.0, 1.0, 0.5])).reshape(1, 1, 3, 3)
    result = simulator._deform_gaussians(
        backend,
        torch.tensor([0]),
        torch.zeros(1, 1, 3),
        deformation,
    )
    expected = torch.diag(torch.tensor([4.0, 4.0, 2.25])) + 1e-6 * torch.eye(3)
    torch.testing.assert_close(result["covariance"][0, 0, 0], expected)
    result["covariance"].sum().backward()
    assert backend["gaussians"]["scale"].grad is not None


def test_opacity_topk_particle_selection() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(max_particles=2, opacity_selection="topk")
    )
    points, indices = simulator._select_gaussians(_gaussian_backend())
    assert indices.tolist() == [1, 2]
    torch.testing.assert_close(points[:, 0], torch.tensor([1.0, 2.0]))


def test_first_particle_selection_is_configurable() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(max_particles=2, opacity_selection="first")
    )
    _, indices = simulator._select_gaussians(_gaussian_backend())
    assert indices.tolist() == [0, 1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_usable_fraction": 0.0},
        {"alignment_quantile": 1.1},
        {"nu_min": 0.4, "nu_max": 0.3},
        {"opacity_selection": "random"},
        {"particle_volume_scale": 0.0},
    ],
)
def test_mpm_config_rejects_invalid_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        EMPMDifferentiableSimulator(EMPMSimulatorConfig(**kwargs))

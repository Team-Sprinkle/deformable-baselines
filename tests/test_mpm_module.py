from __future__ import annotations

import pytest
import torch

from joint_training.empm_simulator import (
    EMPMDifferentiableSimulator,
    EMPMMaterialHead,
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


def _physics_backend(value: float = 0.0):
    return {
        "E_mu": torch.tensor([value], requires_grad=True),
        "nu_mu": torch.tensor([-value], requires_grad=True),
        "phys_logits": torch.full((1, 14), value, requires_grad=True),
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


def test_particle_selection_cache_keeps_indices_fixed_per_sample() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(
            max_particles=2,
            opacity_selection="topk",
            cache_particle_selection=True,
        )
    )
    backend = _gaussian_backend()
    _, first = simulator._select_gaussians(backend, sample_key="sample-a")
    backend["gaussians"]["opacity"] = torch.tensor([[[1.0], [0.1], [0.2]]])
    _, repeated = simulator._select_gaussians(backend, sample_key="sample-a")
    _, other = simulator._select_gaussians(backend, sample_key="sample-b")
    assert repeated.tolist() == first.tolist()
    assert other.tolist() != first.tolist()


def test_material_head_starts_at_empm_bias_for_any_image() -> None:
    config = EMPMSimulatorConfig()
    head = EMPMMaterialHead(config)
    first = head(_physics_backend(-2.0))
    second = head(_physics_backend(3.0))
    for output in (first, second):
        assert output["empm_E_mpa"].item() == pytest.approx(0.008)
        assert output["empm_nu"].item() == pytest.approx(0.3)
        assert output["E_delta_mpa"].item() == 0.0
        assert output["nu_delta"].item() == 0.0
    (first["empm_E_mpa"] + first["empm_nu"]).sum().backward()
    assert head.E_head.weight.grad is not None
    assert head.nu_head.weight.grad is not None


def test_material_decode_gradient_matches_finite_difference() -> None:
    simulator = EMPMDifferentiableSimulator(EMPMSimulatorConfig())
    epsilon = 1e-3
    for key, center in (("empm_E_mpa", 0.008), ("empm_nu", 0.3)):
        latent = torch.tensor([center], requires_grad=True)
        inputs = {**_physics_backend(), key: latent}
        e_pa, nu, _, _ = simulator._decode_material(
            inputs, torch.device("cpu")
        )
        value = e_pa / 1e6 if key == "empm_E_mpa" else nu
        analytic = torch.autograd.grad(value, latent)[0].item()
        plus = dict(inputs)
        minus = dict(inputs)
        plus[key] = torch.tensor([center + epsilon])
        minus[key] = torch.tensor([center - epsilon])
        plus_e, plus_nu, _, _ = simulator._decode_material(
            plus, torch.device("cpu")
        )
        minus_e, minus_nu, _, _ = simulator._decode_material(
            minus, torch.device("cpu")
        )
        plus_value = plus_e / 1e6 if key == "empm_E_mpa" else plus_nu
        minus_value = minus_e / 1e6 if key == "empm_E_mpa" else minus_nu
        numeric = ((plus_value - minus_value) / (2 * epsilon)).item()
        assert analytic == pytest.approx(numeric, rel=2e-3, abs=2e-4)


def test_metric_domain_only_translates_si_coordinates() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(grid_size=16, grid_usable_fraction=0.6)
    )
    points = torch.tensor(
        [[0.10, 0.20, 0.30], [0.14, 0.22, 0.35], [0.11, 0.25, 0.31]]
    )
    controller = torch.zeros(2, 768, 3)
    controller[..., :] = torch.tensor([0.12, 0.22, 0.32])
    local, controller_local, origin, domain_size = simulator._metric_domain(
        points, controller
    )
    torch.testing.assert_close(torch.cdist(local, local), torch.cdist(points, points))
    torch.testing.assert_close(local + origin, points)
    torch.testing.assert_close(controller_local + origin, controller)
    assert domain_size == pytest.approx(
        0.05 / simulator.config.grid_usable_fraction, rel=1e-6
    )
    volume = simulator._particle_volume_m3(local, domain_size)
    assert 0 < volume * points.shape[0] <= domain_size**3


def test_direct_empm_E_nu_produces_constitutive_moduli() -> None:
    simulator = EMPMDifferentiableSimulator(EMPMSimulatorConfig())
    e_pa, nu, bulk_pa, shear_pa = simulator._decode_material(
        {
            **_physics_backend(),
            "empm_E_mpa": torch.tensor([0.011]),
            "empm_nu": torch.tensor([0.28]),
        },
        torch.device("cpu"),
    )
    torch.testing.assert_close(e_pa, torch.tensor([11000.0]))
    torch.testing.assert_close(nu, torch.tensor([0.28]))
    expected_shear = e_pa / (2.0 * (1.0 + nu))
    expected_bulk = e_pa / (3.0 * (1.0 - 2.0 * nu))
    torch.testing.assert_close(shear_pa, expected_shear)
    torch.testing.assert_close(bulk_pa, expected_bulk)
    assert bulk_pa.item() > 0 and shear_pa.item() > 0
    assert -1.0 < nu.item() < 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_usable_fraction": 0.0},
        {"alignment_quantile": 1.1},
        {"nu_min": 0.4, "nu_max": 0.3},
        {"opacity_selection": "random"},
        {"particle_volume_scale": 0.0},
        {"material_parameterization": "invalid"},
        {"min_domain_size_m": 0.0},
    ],
)
def test_mpm_config_rejects_invalid_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        EMPMDifferentiableSimulator(EMPMSimulatorConfig(**kwargs))

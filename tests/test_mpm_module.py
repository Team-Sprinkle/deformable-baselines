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


def test_material_decode_preserves_normalized_center_and_has_finite_gradients() -> None:
    simulator = EMPMDifferentiableSimulator(EMPMSimulatorConfig())
    e_latent = torch.tensor([0.0], requires_grad=True)
    nu_latent = torch.tensor([0.0], requires_grad=True)
    e_pa, nu, bulk_pa, shear_pa = simulator._decode_material(
        {"E_mu": e_latent, "nu_mu": nu_latent}, torch.device("cpu")
    )
    assert e_pa.item() == pytest.approx(8000.0)
    assert nu.item() == pytest.approx(0.3)
    (e_pa / 1e6).sum().backward(retain_graph=True)
    nu.sum().backward()
    assert torch.isfinite(e_latent.grad).all() and e_latent.grad.abs().sum() > 0
    assert nu_latent.grad.item() == pytest.approx(
        simulator.config.nu_std, rel=1e-5
    )


def test_material_decode_gradient_matches_finite_difference() -> None:
    simulator = EMPMDifferentiableSimulator(EMPMSimulatorConfig())
    epsilon = 1e-3
    for key in ("E_mu", "nu_mu"):
        latent = torch.tensor([0.2], requires_grad=True)
        inputs = {
            "E_mu": latent if key == "E_mu" else torch.tensor([0.2]),
            "nu_mu": latent if key == "nu_mu" else torch.tensor([0.2]),
        }
        e_pa, nu, _, _ = simulator._decode_material(
            inputs, torch.device("cpu")
        )
        value = e_pa / 1e6 if key == "E_mu" else nu
        analytic = torch.autograd.grad(value, latent)[0].item()
        plus = dict(inputs)
        minus = dict(inputs)
        plus[key] = torch.tensor([0.2 + epsilon])
        minus[key] = torch.tensor([0.2 - epsilon])
        plus_e, plus_nu, _, _ = simulator._decode_material(
            plus, torch.device("cpu")
        )
        minus_e, minus_nu, _, _ = simulator._decode_material(
            minus, torch.device("cpu")
        )
        plus_value = plus_e / 1e6 if key == "E_mu" else plus_nu
        minus_value = minus_e / 1e6 if key == "E_mu" else minus_nu
        numeric = ((plus_value - minus_value) / (2 * epsilon)).item()
        assert analytic == pytest.approx(numeric, rel=2e-3, abs=2e-4)


def test_adaptive_cfl_increases_substeps_for_stiff_material() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(
            grid_size=16,
            frame_dt=1.0 / 30.0,
            sim_dt=1.0 / 6000.0,
            adaptive_cfl=True,
            cfl_number=0.25,
            max_substeps_per_frame=10000,
        )
    )
    base = round(simulator.config.frame_dt / simulator.config.sim_dt)
    substeps, effective_dt, wave_speed = simulator._compute_substeps(
        torch.tensor([2e7]), torch.tensor([2e6]), 0.05
    )
    assert substeps > base
    assert effective_dt < simulator.config.sim_dt
    assert wave_speed > 0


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
        {"E_mu": torch.tensor([0.3]), "nu_mu": torch.tensor([-0.2])},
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
        {"cfl_number": 0.0},
        {"max_substeps_per_frame": 0},
        {"material_parameterization": "invalid"},
        {"min_domain_size_m": 0.0},
    ],
)
def test_mpm_config_rejects_invalid_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        EMPMDifferentiableSimulator(EMPMSimulatorConfig(**kwargs))

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from joint_training.empm_simulator import (
    DifferentiableMPM,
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
    deformation = torch.diag(torch.tensor([2.0, 1.0, 0.5])).reshape(
        1, 1, 1, 3, 3
    )
    result = simulator._deform_gaussians_batched(
        backend,
        torch.tensor([[0]]),
        torch.zeros(1, 1, 1, 3),
        deformation,
    )
    expected = torch.diag(torch.tensor([4.0, 4.0, 2.25])) + 1e-6 * torch.eye(3)
    torch.testing.assert_close(result["covariance"][0, 0, 0], expected)
    result["covariance"].sum().backward()
    assert backend["gaussians"]["scale"].grad is not None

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


def test_fixed_nu_stays_constant_in_a_batch_while_E_head_learns() -> None:
    mpm = DifferentiableMPM(fixed_nu=0.3)
    head = mpm.material_head
    with torch.no_grad():
        head.nu_head.bias.fill_(-1)
    backend = {
        key: value.expand(5, *value.shape[1:])
        for key, value in _physics_backend().items()
    }
    output = head(backend)
    torch.testing.assert_close(output["empm_nu"], torch.full((5,), 0.3))
    assert not output["empm_nu"].requires_grad
    output["empm_E_mpa"].sum().backward()
    assert head.E_head.bias.grad is not None
    assert head.E_head.bias.grad.item() == pytest.approx(5.0)
    assert not any(parameter.requires_grad for parameter in head.nu_head.parameters())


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


def test_deform360_batch_uses_native_jaws_without_anchoring_far_or_padded_tracks() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(controller_points_per_gripper=4)
    )
    controllers = torch.zeros(1, 2, 8, 3)
    controllers[0, 0, :4, 0] = torch.tensor([0.003, 0.04, 0.006, 0.07])
    controllers[0, 1, :4, 0] = torch.tensor([0.005, 0.035, 0.01, 0.07])
    controllers[:, :, 4:] = 1000.0
    points = torch.tensor([[[0.0, 0.0, 0.0]]])

    tracks, half_sizes = simulator._deform360_controller_boundaries(controllers, points)

    torch.testing.assert_close(
        tracks[0, :, :2, 0], torch.tensor([[0.0, 0.04], [0.002, 0.035]])
    )
    torch.testing.assert_close(half_sizes[:2], torch.full((2, 3), 0.015))
    torch.testing.assert_close(half_sizes[2:], torch.zeros(2, 3))


def test_deform360_contact_requires_nearby_simulated_particles_for_each_jaw() -> None:
    from joint_training.empm_contacts import jaw_contact_mask

    taxels = torch.tensor([[[[0.002, 0.0, 0.0]], [[0.021, 0.0, 0.0]]]])
    particles = torch.zeros(1, 1, 3)
    assert jaw_contact_mask(taxels, particles, 0.01).tolist() == [[True, False]]
    particles[..., 0] = 0.019
    assert jaw_contact_mask(taxels, particles, 0.01).tolist() == [[False, True]]


def test_upstream_jaw_uses_measured_frame_velocity_from_the_initial_anchor() -> None:
    simulator = EMPMDifferentiableSimulator(EMPMSimulatorConfig(
        implementation="native", controller_velocity_mode="empm_displacement",
    ))
    measured = torch.tensor([[[0.51, 0.5, 0.5]], [[0.52, 0.5, 0.5]], [[0.54, 0.5, 0.5]]])
    anchor = torch.tensor([[0.5, 0.5, 0.5]])
    half_sizes = torch.full_like(anchor, 0.015)
    solver = Mock()
    simulator._add_controller_boundaries(
        solver, measured, anchor, 10, 1.0,
        register=True, native_half_sizes=half_sizes, native_initial_centers=anchor,
    )
    start, widths, velocities = solver.set_jaw_schedule.call_args.args
    assert torch.equal(start, anchor)
    assert torch.equal(widths, half_sizes)
    assert torch.equal(velocities, (measured[1:] - measured[:-1]) * 100.0)
    assert solver.set_jaw_schedule.call_args.kwargs == {"update": False}


def test_observed_depth_seeds_take_only_input_view_foreground_pixels() -> None:
    from joint_training.observed_geometry import observed_gaussian_seeds

    masks = torch.zeros(1, 1, 2, 1, 3, 4)
    masks[0, 0, 0, 0, 0, 1] = 1
    masks[0, 0, 1, 0, 0, 0] = 1
    masks[0, 0, 1, 0, 1, 2] = 1
    batch = {
        "input_images": torch.zeros(1, 1, 4, 3, 4),
        "input_camera_idx": torch.tensor([[9]]),
        "input_frame_idx": torch.tensor([[8]]),
        "test_camera_idx": torch.tensor([[7, 9]]),
        "input_intr": torch.tensor([[[1.0, 1.0, 0.5, 0.5]]]),
        "metric": {"input_c2ws": torch.eye(4).view(1, 1, 4, 4)},
        "rollout": {"point_visibility": torch.ones(1, 2, 2, dtype=torch.bool)},
        "dynamic": {"masks": masks, "frame_indices": torch.tensor([[8]])},
    }
    surface = torch.tensor([[[0.0, 0.0, 1.0], [2.0, 1.0, 1.0]]])
    opacity = torch.ones(1, 12)
    opacity[:, [0, 6]] = 0.25

    indices, points = observed_gaussian_seeds(batch, surface, opacity, 2, 3.0)

    order = indices[0].argsort()
    torch.testing.assert_close(indices[0, order], torch.tensor([0, 6]))
    torch.testing.assert_close(points[0, order], surface[0])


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

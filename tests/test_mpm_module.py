from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from joint_training.empm_native_simulator import NativeEMPMSimulator
from joint_training.empm_simulator import (
    DifferentiableMPM,
    EMPMDifferentiableSimulator,
    EMPMMaterialHead,
    EMPMSimulatorConfig,
    bounded_E_mpa,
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
        assert output["empm_E_mpa"].item() == pytest.approx(config.E_mpa_bias)
        assert output["empm_nu"].item() == pytest.approx(0.3)
        assert output["E_delta_mpa"].item() == pytest.approx(0.0, abs=1e-6)
        assert output["nu_delta"].item() == 0.0
    (first["empm_E_mpa"] + first["empm_nu"]).sum().backward()
    assert head.E_head.weight.grad is not None
    assert head.nu_head.weight.grad is not None


def test_network_steps_scale_E_and_it_can_leave_its_limits() -> None:
    config = EMPMSimulatorConfig()
    raw = torch.tensor([-0.5, 0.0, 0.5, 6.0], requires_grad=True)
    e = bounded_E_mpa(raw, config)
    assert e[1].item() == pytest.approx(config.E_mpa_bias)
    assert (e[2] / e[1]).item() == pytest.approx((e[1] / e[0]).item(), rel=0.1)
    assert config.E_mpa_min < e.min() and 0.9 * config.E_mpa_max < e[3] < config.E_mpa_max
    e.sum().backward()
    assert (raw.grad > 0).all()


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
    assert head.E_head.bias.grad.item() > 0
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


def test_deform360_contact_requires_nearby_simulated_particles_for_each_jaw() -> None:
    from joint_training.empm_contacts import jaw_contact_mask

    taxels = torch.tensor([[[[0.002, 0.0, 0.0]], [[0.021, 0.0, 0.0]]]])
    particles = torch.zeros(1, 1, 3)
    assert jaw_contact_mask(taxels, particles, 0.01).tolist() == [[True, False]]
    particles[..., 0] = 0.019
    assert jaw_contact_mask(taxels, particles, 0.01).tolist() == [[False, True]]


def test_upstream_jaw_uses_measured_frame_velocity_from_the_initial_anchor() -> None:
    simulator = NativeEMPMSimulator()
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
    from joint_training.observed_geometry import observed_gaussian_seeds, observed_surface_gaussian_indices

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

    padded = torch.cat((surface, surface[:, :1]), dim=1)
    selected = observed_surface_gaussian_indices(batch, padded, torch.tensor([[True, True, False]]), opacity)
    assert selected.tolist() == [[0, 6, 0]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dx_m": 0.0},
        {"alignment_quantile": 1.1},
        {"nu_min": 0.4, "nu_max": 0.3},
        {"opacity_selection": "random"},
        {"fill_spacing_m": 0.0},
        {"material_parameterization": "invalid"},
        {"density": 0.0},
    ],
)
def test_mpm_config_rejects_invalid_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        EMPMDifferentiableSimulator(EMPMSimulatorConfig(**kwargs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the solver runs on CUDA")
def test_a_scene_without_recorded_motion_falls_freely() -> None:
    from joint_training.data.common import empty_rollout
    from joint_training.data.scene import make_scene

    side = torch.arange(4) * 0.005
    xyz = torch.cartesian_prod(side, side, side)[None].cuda()
    count = xyz.shape[1]
    rotation = torch.zeros(1, count, 4, device="cuda")
    rotation[..., 0] = 1
    backend = {key: value.cuda() for key, value in _physics_backend().items()}
    backend["gaussians"] = {
        "xyz": xyz, "opacity": torch.ones(1, count, 1, device="cuda"), "rotation": rotation,
        "scale": torch.full((1, count, 3), -6.0, device="cuda"), "feature": torch.zeros(1, count, 1, 3, device="cuda"),
    }
    identity = torch.eye(4, device="cuda")[None]
    scene = make_scene(torch.full((4,), 0.02), (0.0, -9.8, 0.0))
    batch = {
        "rollout": empty_rollout(), "scene": {key: value[None].cuda() for key, value in scene.items()},
        "metric": {"model_to_world": identity, "world_to_model": identity},
    }
    batch["scene"]["underside_hidden"][:] = True  # training runs the whole model in mixed precision
    batch["scene"]["plane_point"][:, 1] = -1.0
    batch["scene"]["plane_normal"][:, 1] = 1.0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = DifferentiableMPM(EMPMSimulatorConfig(max_frames=5, max_particles=count)).cuda()(backend, batch)
    fallen = (output["object_points_m"][0, -1] - output["object_points_m"][0, 0]).mean(0)
    assert fallen[1].item() == pytest.approx(-0.5 * 9.8 * 0.08**2, rel=0.05)
    assert "target_object_points_m" not in output


def test_added_points_take_the_mean_of_near_known_ones() -> None:
    from joint_training.postprocess import spread

    points = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0], [0.5, 0, 0], [0.0, 0, 1e-7]]])
    values = torch.tensor([[[1.0], [3.0], [100.0]]], requires_grad=True)
    known = torch.tensor([[True, True, False]])
    active = torch.tensor([[True, True, True, True, False]])
    out = spread(values, known, points, active)
    assert out[0, :2, 0].tolist() == [1.0, 3.0]
    assert 1.0 < out[0, 2, 0].item() < 3.0  # not known itself
    assert abs(out[0, 3, 0].item() - 2.0) < 1e-5
    out.sum().backward()
    assert values.grad[0, 2, 0] == 0 and (values.grad[0, :2, 0] > 1).all()


def test_a_wider_share_leaves_less_difference_between_neighbours() -> None:
    from joint_training.empm_simulator import EMPMSimulatorConfig
    from joint_training.postprocess import shared

    generator = torch.Generator().manual_seed(2)
    points = torch.rand(1, 3000, 3, generator=generator) * torch.tensor([0.2, 0.03, 0.03])
    raw = torch.randn(1, 3000, 1, generator=generator) + (points[..., :1] * 60).sin() * 3
    known = torch.ones(1, 3000, dtype=torch.bool)
    apart = torch.cdist(points[0], points[0])
    pairs = ((apart > 0.01) & (apart < 0.02)).nonzero().T
    change = [(out[0, pairs[0]] - out[0, pairs[1]]).abs().mean() for out in (shared(raw, known, points, width) for width in (0.01, 0.02, 0.04, 0.08))]
    assert all(wider < 0.8 * narrower for narrower, wider in zip(change, change[1:]))
    with pytest.raises(ValueError):
        EMPMSimulatorConfig(material_share_m=0.0).validate()


def test_velocity_comes_from_the_frame_before_only() -> None:
    from joint_training.data.deform360_scene import velocity_from_before

    points = torch.zeros(4, 3, 3)
    points[:, :, 0] = torch.tensor([0.0, 1.0, 3.0])
    points[1:, 0, 1], points[3] = 0.1, 9.0
    valid = torch.ones(4, 3, dtype=torch.bool)
    times = torch.tensor([0.0, 0.5, 0.75, 1.0])
    assert not velocity_from_before(points, valid, times, 0).any()
    assert torch.allclose(velocity_from_before(points, valid, times, 1)[0], torch.tensor([0.0, 0.2, 0.0]))
    valid[1, 1] = False
    assert torch.allclose(velocity_from_before(points, valid, times, 1)[1], torch.tensor([0.0, 0.2, 0.0]))


def test_neighbours_share_their_values_and_far_points_do_not() -> None:
    from joint_training.postprocess import shared

    generator = torch.Generator().manual_seed(0)
    points = torch.rand(2, 400, 3, generator=generator) * 0.05
    points[:, 200:, 0] += 1.0  # a second lump far away
    known = torch.ones(2, 400, dtype=torch.bool)
    known[1, 390:] = False
    assert torch.allclose(shared(torch.full((2, 400, 1), 3.0), known, points, 0.01), torch.tensor(3.0))
    noise = torch.randn(2, 400, 1, generator=generator)
    noise[:, 200:] += 50
    noise.requires_grad_()
    out = shared(noise, known, points, 0.01)
    assert out[0, :200].std() < 0.7 * noise[0, :200].std()
    assert out[0, :200].abs().max() < 5 and (out[0, 200:] > 45).all()
    slope = torch.autograd.grad(out[0, 0, 0], noise)[0]
    assert (slope[0, :200] != 0).sum() > 5 and not slope[0, 200:].any() and not slope[1].any()


@pytest.mark.parametrize("E_each, nu_each", [(False, False), (True, False), (False, True), (True, True)])
def test_E_and_nu_for_every_point_are_switched_on_their_own(E_each, nu_each) -> None:
    from joint_training.empm_simulator import EMPMMaterialHead, EMPMSimulatorConfig

    config = EMPMSimulatorConfig(E_per_point=E_each, nu_per_point=nu_each)
    head = EMPMMaterialHead(config)
    out = head({"E_mu": torch.zeros(2), "nu_mu": torch.zeros(2), "phys_logits": torch.zeros(2, 14), "pixel_features": torch.randn(2, 50, 128)})
    assert ("empm_E_mpa_per_gaussian" in out) == E_each and ("empm_nu_per_gaussian" in out) == nu_each
    if E_each:  # an untrained head starts from the common value
        assert torch.allclose(out["empm_E_mpa_per_gaussian"], torch.full((2, 50), config.E_mpa_bias))
    if nu_each:
        assert torch.allclose(out["empm_nu_per_gaussian"], torch.full((2, 50), config.nu_bias))
        with pytest.raises(ValueError):
            EMPMMaterialHead(config, fixed_nu=0.3)


def test_points_that_nothing_is_near_are_left_out():
    from joint_training.postprocess import strays

    line = torch.stack((torch.arange(20) * 0.01, torch.zeros(20), torch.full((20,), 0.1)), -1)
    points = torch.cat((line, torch.tensor([[0.1, 0.0, 0.4], [0.1, 0.029, 0.1]])))[None]  # one far away, one just in reach
    active = torch.ones(1, 22, dtype=torch.bool)
    expected = torch.zeros(1, 22, dtype=torch.bool)
    expected[0, 20] = True
    assert torch.equal(strays(points, active, 0.01), expected)
    assert not strays(points[:, 20:21], active[:, :1], 0.01).any()  # all there is
    padded = torch.cat((points, points[:, :1].repeat(1, 3, 1)), 1)
    assert torch.equal(strays(padded, torch.cat((active, active.new_zeros(1, 3)), 1), 0.01)[:, :22], expected)


def test_the_hand_may_first_touch_after_the_simulated_frames() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Scene MPM tests need CUDA")
    from joint_training.data.common import empty_rollout
    from joint_training.data.scene import make_bodies, make_scene

    points = torch.cartesian_prod(*[torch.arange(4) * 0.005] * 3) + torch.tensor([0.0, 0.4, 0.0])
    planes = torch.cat((torch.eye(3), -torch.eye(3))).repeat(2, 1, 1)
    planes = torch.cat((planes, torch.full((2, 6, 1), 0.01)), -1)
    face = torch.tensor([[-0.2, 0.4, 0.0], [0.2, 0.4, 0.0]]).expand(12, 2, 3)
    scene = make_scene(torch.full((11,), 1 / 30), (0.0, -9.8, 0.0), bodies=make_bodies(torch.eye(3).expand(12, 2, 3, 3), face, planes))
    scene["body_felt"] = torch.zeros(12, 2, dtype=torch.bool)
    scene["body_felt"][9:] = True
    scene["body_pad"] = torch.tensor([[0.01, 0.01, 1.0], [0.01, 0.01, 1.0]])
    count = len(points)
    batch = {"scene": {key: value[None].cuda() for key, value in scene.items()}, "rollout": empty_rollout()}
    one = torch.ones(1, device="cuda")
    simulator = EMPMSimulatorConfig(max_frames=3, max_particles=count).build().cuda()
    positions, _, _ = simulator._rollout(points[None].cuda(), None, 5e4 * one, 0.3 * one, 3, batch, needs_deformation=False)
    assert positions.shape == (1, 3, count, 3) and torch.isfinite(positions).all()

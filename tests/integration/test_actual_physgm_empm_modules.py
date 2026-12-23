from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import yaml

from joint_training import (
    DifferentiableMPM,
    EMPMDifferentiableSimulator,
    EMPMSimulatorConfig,
    PhysGMBackend,
    PhysGMDynamicRenderer,
    UnifiedDataLoader,
    UnifiedDataLoaderConfig,
)
from joint_training.data import move_batch_to_device
from joint_training.datasets import PreparedDeform360Dataset
from joint_training.loss_components import (
    ChamferTrajectoryLoss,
    DynamicRenderingLoss,
    TrackedTrajectoryLoss,
)


pytestmark = pytest.mark.actual_model


@pytest.fixture(scope="module")
def actual_context():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    repo = Path(os.environ.get("DEFORMABLE_REPO_ROOT", "/workspace/repo"))
    data = Path(
        os.environ.get(
            "DEFORMABLE_DATA_ROOT", "/home/ubuntu/data/deformable-baselines"
        )
    )
    source = Path(
        os.environ.get(
            "PHYSGM_SOURCE_ROOT",
            repo / "outputs/physgm_training/source-empm",
        )
    )
    checkpoint = repo / "PhysGM/checkpoints/checkpoint.pt"
    if not source.is_dir() or not checkpoint.is_file() or not data.is_dir():
        pytest.skip("Actual model inputs are unavailable")
    sys.path.insert(0, str(source))
    from easydict import EasyDict as edict
    from model.physgm import PhysGM  # type: ignore[import-not-found]

    device = torch.device("cuda:0")
    config = edict(
        yaml.safe_load((repo / "configs/physgm/train_a10_smoke.yaml").read_text())
    )
    model = PhysGM(config, device).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    status = model.load_state_dict(state.get("model", state), strict=False)
    assert not status.missing_keys
    assert not status.unexpected_keys
    backend = PhysGMBackend(model).to(device).eval()
    dataset = PreparedDeform360Dataset(
        data / "deform360_prepared_1pct",
        num_dynamic_frames=2,
        max_rollout_frames=2,
        min_controller_motion_m=1e-5,
        max_controller_object_distance_m=0.02,
        resize=256,
    )
    loader = UnifiedDataLoader(
        {"deform360": dataset},
        {"deform360": 1},
        UnifiedDataLoaderConfig(num_workers=0, pin_memory=False, shuffle=False),
    )
    batch = move_batch_to_device(next(iter(loader)), device)
    return backend, batch


def test_actual_physgm_is_deterministic_and_finite(actual_context) -> None:
    backend, batch = actual_context
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        first = backend(batch)
        second = backend(batch)
    for key in ("E_mu", "E_var", "nu_mu", "nu_var", "phys_logits"):
        assert torch.isfinite(first[key]).all()
        torch.testing.assert_close(first[key], second[key])
    xyz_first = first["gaussians"]["xyz"]
    xyz_second = second["gaussians"]["xyz"]
    assert xyz_first.shape == (1, 262144, 3)
    assert torch.isfinite(xyz_first).all()
    torch.testing.assert_close(xyz_first[:, :1024], xyz_second[:, :1024])


def test_actual_empm_rollout_resets_and_renders_reasonably(actual_context) -> None:
    backend, batch = actual_context
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        perception = backend(batch)
    mpm = DifferentiableMPM(
        EMPMSimulatorConfig(
            max_frames=2,
            max_particles=128,
            grid_size=16,
            sim_dt=1.0 / 6000.0,
        )
    ).to("cuda:0")
    first = mpm(perception, batch)
    second = mpm(perception, batch)
    torch.testing.assert_close(
        first["tracked_object_points_m"], second["tracked_object_points_m"]
    )
    torch.testing.assert_close(first["object_points_m"], second["object_points_m"])
    rendered = PhysGMDynamicRenderer()(perception, first, batch)
    first["renderings"] = rendered
    assert rendered.shape[:3] == (1, 2, 4)
    assert torch.isfinite(rendered).all()
    assert 0.0 <= rendered.min() <= rendered.max() <= 1.0
    assert (rendered[:, 1] - rendered[:, 0]).abs().mean() > 0
    masks = batch["dynamic"]["masks"]
    assert masks.shape[:4] == (1, 2, 4, 1)
    assert 0.0 < masks.mean() < 1.0
    losses = {}
    for module in (
        TrackedTrajectoryLoss(),
        ChamferTrajectoryLoss(),
        DynamicRenderingLoss(),
    ):
        losses.update(module(perception, first, batch))
    assert all(torch.isfinite(value) and value >= 0 for value in losses.values())
    assert losses["trajectory_loss"] > 0
    assert losses["chamfer_loss"] > 0
    assert losses["dynamic_rendering_loss"] > 0
    assert 0 <= losses["dynamic_opacity_loss"] < 1


def _cuboid_points(center: torch.Tensor, half_size: torch.Tensor) -> torch.Tensor:
    signs = torch.tensor(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ],
        device=center.device,
        dtype=center.dtype,
    )
    return center + signs * half_size


def test_synthetic_trajectory_optimizes_E_and_nu_without_labels() -> None:
    device = torch.device("cuda:0")
    axis = torch.linspace(0.04, 0.06, 3, device=device)
    initial = torch.cartesian_prod(axis, axis, axis)
    placeholder = initial.unsqueeze(0).repeat(2, 1, 1).unsqueeze(0)

    base_center = torch.tensor([0.035, 0.05, 0.05], device=device)
    half_size = torch.tensor([0.008, 0.025, 0.025], device=device)
    controllers = []
    for displacement in (
        torch.tensor([0.004, 0.0, 0.0], device=device),
        torch.tensor([0.0, 0.004, 0.0], device=device),
    ):
        controllers.append(
            torch.stack(
                [
                    _cuboid_points(base_center, half_size),
                    _cuboid_points(base_center + displacement, half_size),
                ]
            ).unsqueeze(0)
        )

    config = EMPMSimulatorConfig(
        particle_source="rollout",
        max_frames=2,
        max_particles=27,
        grid_size=8,
        frame_dt=0.01,
        sim_dt=0.0005,
        density=1000.0,
        controller_points_per_gripper=8,
        controller_padding_cells=0.5,
        grid_usable_fraction=0.7,
        min_domain_size_m=0.08,
        material_parameterization="empm_E_nu",
        E_mpa_bias=0.008,
        nu_bias=0.3,
    )
    simulator = EMPMDifferentiableSimulator(config).to(device)
    true_E = torch.tensor([0.0105], device=device)
    true_nu = torch.tensor([0.275], device=device)

    def run(E_latent, nu_latent, controller, target):
        backend = {
            "gaussians": {"xyz": torch.zeros(1, 1, 3, device=device)},
            "E_mu": torch.zeros(1, device=device),
            "nu_mu": torch.zeros(1, device=device),
            "empm_E_mpa": E_latent,
            "empm_nu": nu_latent,
        }
        batch = {
            "sample_id": ["synthetic"],
            "rollout": {
                "object_points_m": target,
                "controller_points_m": controller,
            },
        }
        return simulator(backend, batch)["object_points_m"]

    with torch.no_grad():
        targets = [
            run(true_E, true_nu, controller, placeholder).detach()
            for controller in controllers
        ]

    E_latent = torch.nn.Parameter(torch.tensor([0.003], device=device))
    nu_latent = torch.nn.Parameter(torch.tensor([0.35], device=device))

    def objective(E_value, nu_value):
        value = torch.zeros((), device=device)
        for controller, target in zip(controllers, targets):
            predicted = run(E_value, nu_value, controller, target)
            scale = (
                (target[:, 1:] - target[:, :1])
                .norm(dim=-1)
                .amax()
                .clamp_min(1e-5)
            )
            value = value + (
                (predicted[:, 1:] - target[:, 1:]) / scale
            ).square().mean()
        return value

    initial_loss = objective(E_latent, nu_latent)
    analytic = torch.autograd.grad(
        initial_loss, (E_latent, nu_latent), retain_graph=False
    )
    epsilons = (1e-4, 1e-3)
    numeric = []
    with torch.no_grad():
        for index, epsilon in enumerate(epsilons):
            plus = [E_latent.detach().clone(), nu_latent.detach().clone()]
            minus = [E_latent.detach().clone(), nu_latent.detach().clone()]
            plus[index] += epsilon
            minus[index] -= epsilon
            numeric.append(
                float((objective(*plus) - objective(*minus)) / (2.0 * epsilon))
            )
    analytic_values = [float(value.item()) for value in analytic]
    assert all(
        analytic_value * numeric_value > 0
        for analytic_value, numeric_value in zip(analytic_values, numeric)
    ), f"adjoint mismatch: analytic={analytic_values}, numeric={numeric}"

    optimizer = torch.optim.Adam(
        [
            {"params": [E_latent], "lr": 0.001},
            {"params": [nu_latent], "lr": 0.005},
        ]
    )
    losses = []
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(E_latent, nu_latent)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < 0.6 * losses[0]
    assert abs(E_latent.item() - true_E.item()) < abs(0.003 - true_E.item())
    assert 0.01 <= nu_latent.item() <= 0.49
    assert nu_latent.item() != pytest.approx(0.35)

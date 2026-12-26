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
        include_scene=True,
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


def test_synthetic_trajectory_recovers_E_without_labels() -> None:
    """A gripped block sags under gravity; its trajectory alone must identify E."""
    from joint_training.data.scene import face_surfaces, make_scene

    device, frames = torch.device("cuda:0"), 6
    axis = lambda length: (torch.arange(round(length / 0.0025)) + 0.5) * 0.0025
    points = torch.cartesian_prod(axis(0.05), axis(0.01), axis(0.01)).float().to(device)
    corners = torch.tensor([
        [[-0.002, -0.002, 0.0], [0.012, -0.002, 0.0], [-0.002, 0.012, 0.0]],
        [[-0.002, -0.002, 0.01], [0.012, -0.002, 0.01], [-0.002, 0.012, 0.01]],
    ]).expand(frames, 2, 3, 3)
    scene = make_scene(
        torch.full((frames - 1,), 0.01), (0.0, -9.8, 0.0),
        surfaces=face_surfaces(corners, torch.ones(2, dtype=torch.bool), torch.tensor([0.01])),
    )
    config = EMPMSimulatorConfig(particle_source="rollout", max_frames=frames, density=1000.0, fill_spacing_m=None)
    simulator = EMPMDifferentiableSimulator(config).to(device)
    observed = points.expand(1, frames, -1, 3)
    batch = {
        "scene": {key: value[None].to(device) for key, value in scene.items()},
        "rollout": {
            "object_points_m": observed, "controller_points_m": observed[:, :, :1],
            "point_visibility": torch.ones(observed.shape[:3], dtype=torch.bool, device=device),
            "motion_valid": torch.ones(observed.shape[:3], dtype=torch.bool, device=device),
        },
    }

    def run(log_E):
        return simulator({"empm_E_mpa": log_E.exp(), "empm_nu": torch.tensor([0.3], device=device)}, batch)["object_points_m"]

    true = torch.tensor([0.03], device=device)
    with torch.no_grad():
        target = run(true.log())
    log_E = torch.nn.Parameter(torch.tensor([0.1], device=device).log())
    optimizer = torch.optim.Adam([log_E], lr=0.1)
    losses = []
    for _ in range(90):  # Adam overshoots the minimum before it settles
        optimizer.zero_grad()
        loss = ((run(log_E) - target) * 1e3).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.05 * losses[0]
    assert log_E.exp().item() == pytest.approx(true.item(), rel=0.15)

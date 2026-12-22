from __future__ import annotations

import torch
from torch import nn

from joint_training import (
    BackendConfig,
    CommonPhysicsHead,
    PhysGMBackend,
    PostMPMLossRouter,
    PostMPMLossWeights,
    Splatt3RBackend,
    UnifiedDynamicModel,
    UnifiedModelWrapper,
    UnifiedTrainingLoss,
    build_geometry_backend,
)
from joint_training.empm_simulator import (
    EMPMDifferentiableSimulator,
    EMPMSimulatorConfig,
)


def _physgm_inputs() -> dict:
    batch_size, input_views, target_views = 1, 2, 3
    return {
        "input_images": torch.ones(batch_size, input_views, 4, 8, 8),
        "input_intr": torch.ones(batch_size, input_views, 4),
        "input_c2ws": torch.eye(4).repeat(batch_size, input_views, 1, 1),
        "test_images": torch.ones(batch_size, target_views, 4, 8, 8),
        "test_intr": torch.ones(batch_size, target_views, 4),
        "test_c2ws": torch.eye(4).repeat(batch_size, target_views, 1, 1),
        "pos_avg_inv": torch.eye(4).repeat(batch_size, 1, 1),
        "scene_scale": torch.ones(batch_size),
        "physical_class": torch.zeros(batch_size, dtype=torch.long),
        "E": torch.zeros(batch_size),
        "nu": torch.zeros(batch_size),
    }


class _PhysGM(nn.Module):
    def __init__(self):
        super().__init__()
        self.saw_target = False

    def forward(self, inputs):
        self.saw_target = "test_images" in inputs
        return {
            "gaussians": {"xyz": torch.zeros(1, 4, 3)},
            "phys_logits": torch.zeros(1, 14),
            "E_mu": torch.zeros(1),
            "E_var": torch.ones(1),
            "nu_mu": torch.zeros(1),
            "nu_var": torch.ones(1),
        }


def test_physgm_backend_withholds_pre_mpm_rendering_target() -> None:
    model = _PhysGM()
    output = PhysGMBackend(model)(_physgm_inputs())
    assert model.saw_target is False
    assert output["gaussians"]["xyz"].shape == (1, 4, 3)


class _Splatt3R(nn.Module):
    def forward(self, _batch):
        return {
            "gaussians": {"xyz": torch.zeros(2, 5, 3)},
            "global_features": torch.ones(2, 6, 16),
        }


def test_splatt3r_backend_adds_common_physics_head() -> None:
    backend = Splatt3RBackend(_Splatt3R(), CommonPhysicsHead(16, hidden_dim=8))
    output = backend({})
    assert output["phys_logits"].shape == (2, 14)
    assert output["E_mu"].shape == (2,)
    assert output["nu_var"].shape == (2,)


def test_backend_factory_is_configurable() -> None:
    physgm = _PhysGM()
    assert isinstance(
        build_geometry_backend(BackendConfig("physgm"), physgm=physgm),
        PhysGMBackend,
    )
    assert isinstance(
        build_geometry_backend(
            BackendConfig("splatt3r"),
            splatt3r=_Splatt3R(),
            splatt3r_physics_head=CommonPhysicsHead(16),
        ),
        Splatt3RBackend,
    )


class _TrainableBackend(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.2))

    def forward(self, _batch):
        xyz = self.offset.expand(1, 2, 3)
        return {
            "gaussians": {"xyz": xyz},
            "phys_logits": torch.zeros(1, 14, device=xyz.device),
            "E_mu": self.offset.reshape(1),
            "E_var": torch.ones(1, device=xyz.device),
            "nu_mu": self.offset.reshape(1),
            "nu_var": torch.ones(1, device=xyz.device),
        }


class _DifferentiableSimulator(nn.Module):
    def forward(self, backend_output, batch):
        target = batch["rollout"]["object_points_m"]
        offset = backend_output["E_mu"].view(1, 1, 1, 1)
        return {
            "object_points_m": target + offset,
            "deformed_gaussians": backend_output["gaussians"],
        }


class _DynamicRenderer(nn.Module):
    def forward(self, backend_output, _simulation_output, batch):
        target = batch["dynamic"]["images"]
        value = backend_output["gaussians"]["xyz"].mean()
        rgb = value.expand(*target.shape[:-3], 3, *target.shape[-2:])
        alpha = torch.ones_like(target[..., 3:4, :, :])
        return torch.cat([rgb, alpha], dim=-3)


def _dynamic_batch() -> dict:
    batch_size, frames, points, views, height, width = 1, 2, 2, 1, 4, 4
    return {
        "dataset_name": ["deform360"],
        "supervision": {"has_trajectory": torch.tensor([True])},
        "rollout": {
            "object_points_m": torch.zeros(batch_size, frames, points, 3),
            "point_visibility": torch.ones(
                batch_size, frames, points, dtype=torch.bool
            ),
            "motion_valid": torch.ones(batch_size, frames, points, dtype=torch.bool),
        },
        "dynamic": {
            "images": torch.cat(
                [
                    torch.zeros(batch_size, frames, views, 3, height, width),
                    torch.ones(batch_size, frames, views, 1, height, width),
                ],
                dim=3,
            )
        },
    }


def test_losses_are_post_mpm_and_reach_backend() -> None:
    backend = _TrainableBackend()
    model = UnifiedDynamicModel(
        backend,
        simulator=_DifferentiableSimulator(),
        dynamic_renderer=_DynamicRenderer(),
        loss_router=PostMPMLossRouter(),
    )
    output = model(_dynamic_batch())
    assert output["loss"]["trajectory_loss"].item() > 0
    assert output["loss"]["dynamic_rendering_loss"].item() > 0
    output["loss"]["total_loss"].backward()
    assert backend.offset.grad is not None
    assert backend.offset.grad.abs().item() > 0


def test_public_wrapper_and_loss_classes_are_modular() -> None:
    assert UnifiedDynamicModel is UnifiedModelWrapper
    assert isinstance(UnifiedTrainingLoss(), nn.Module)


def test_wrapper_skips_simulator_for_physics_label_batch() -> None:
    class MustNotRun(nn.Module):
        def forward(self, *_args):
            raise AssertionError("Simulator must not run without dynamic supervision")

    backend = _TrainableBackend()
    model = UnifiedModelWrapper(backend, simulator=MustNotRun())
    batch = {
        "dataset_name": ["physassets"],
        "supervision": {
            "has_trajectory": torch.tensor([False]),
            "has_physics_label": torch.tensor([True]),
        },
        "physical_class": torch.tensor([4]),
        "E": torch.tensor([0.5]),
        "nu": torch.tensor([-0.25]),
    }
    output = model(batch)
    assert output["simulation"] is None
    assert output["loss"]["E_loss"].item() > 0
    output["loss"]["total_loss"].backward()
    assert backend.offset.grad is not None


def test_chamfer_allows_gaussian_and_track_count_mismatch() -> None:
    backend = _TrainableBackend()

    class DifferentPointCountSimulator(nn.Module):
        def forward(self, backend_output, batch):
            target = batch["rollout"]["object_points_m"]
            offset = backend_output["E_mu"].view(1, 1, 1, 1)
            predicted = target[:, :, :1] + offset
            return {
                "object_points_m": predicted,
                "tracked_object_points_m": target + offset,
            }

    model = UnifiedDynamicModel(
        backend,
        simulator=DifferentPointCountSimulator(),
        loss_router=PostMPMLossRouter(
            PostMPMLossWeights(
                trajectory=1.0,
                chamfer=1.0,
                dynamic_rendering=0.0,
                dynamic_opacity=0.0,
            )
        ),
    )
    batch = _dynamic_batch()
    batch.pop("dynamic")
    output = model(batch)
    assert output["loss"]["trajectory_loss"].item() > 0
    assert output["loss"]["chamfer_loss"].item() > 0
    output["loss"]["total_loss"].backward()
    assert backend.offset.grad is not None


def test_gaussian_similarity_alignment_matches_observed_scale_and_center() -> None:
    predicted = torch.tensor(
        [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], requires_grad=True
    )
    observed = torch.tensor([[-0.1, 1.0, 0.0], [0.1, 1.0, 0.0]])
    aligned = EMPMDifferentiableSimulator()._align_to_observation(
        predicted, observed
    )
    torch.testing.assert_close(aligned.mean(0), observed.mean(0))
    observed_radius = torch.linalg.vector_norm(
        observed - observed.mean(0), dim=-1
    ).quantile(0.95)
    aligned_radius = torch.linalg.vector_norm(
        aligned - aligned.mean(0), dim=-1
    ).quantile(0.95)
    torch.testing.assert_close(aligned_radius, observed_radius)
    aligned.sum().backward()
    assert predicted.grad is not None


def test_mpm_deformed_covariance_is_strictly_psd() -> None:
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(covariance_epsilon=1e-6)
    )
    backend = {
        "gaussians": {
            "scale": torch.full((1, 2, 3), -10.0, requires_grad=True),
            "rotation": torch.tensor(
                [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]
            ),
            "feature": torch.zeros(1, 2, 1, 3),
            "opacity": torch.zeros(1, 2, 1),
        }
    }
    deformation = torch.eye(3).repeat(2, 2, 1, 1)
    result = simulator._deform_gaussians(
        backend,
        torch.tensor([0, 1]),
        torch.zeros(2, 2, 3),
        deformation,
    )
    eigenvalues = torch.linalg.eigvalsh(result["covariance"])
    assert eigenvalues.min().item() >= 1e-6
    result["covariance"].sum().backward()
    assert backend["gaussians"]["scale"].grad is not None

from __future__ import annotations

import pytest
from torch import nn
from omegaconf import OmegaConf

from joint_training.engine import ModuleFactory, compose_cfg


def test_default_hydra_graph_composes() -> None:
    cfg = compose_cfg(overrides=["device=cpu"])
    assert cfg.datasets.deform360._target_.endswith("PreparedDeform360Dataset")
    assert cfg.dataloader._target_.endswith("UnifiedDataLoader")
    assert cfg.model._target_.endswith("UnifiedModelWrapper")
    assert cfg.loss._target_.endswith("UnifiedTrainingLoss")
    assert cfg.loss.components.trajectory._target_.endswith(
        "TrackedTrajectoryLoss"
    )
    assert cfg.loss.components.chamfer._target_.endswith(
        "ChamferTrajectoryLoss"
    )
    assert cfg.loss.components.rendering._target_.endswith(
        "DynamicRenderingLoss"
    )
    assert cfg.loss.components.physics._target_.endswith("PhysicsLabelLoss")
    assert cfg.mpm._target_.endswith("DifferentiableMPM")
    assert cfg.validator._target_.endswith("PipelineValidator")
    assert cfg.datasets.deform360.min_controller_motion_m > 0
    assert cfg.datasets.deform360.max_controller_object_distance_m == pytest.approx(
        0.02
    )
    assert cfg.mpm.config.grid_usable_fraction == pytest.approx(0.6)
    assert cfg.mpm.config.material_parameterization == "empm_E_nu"
    assert cfg.mpm.config.nu_max == pytest.approx(0.45)
    assert cfg.mpm.config.E_mpa_bias == pytest.approx(0.008)
    assert cfg.mpm.config.sim_dt == pytest.approx(1e-3)
    assert cfg.mpm.config.coordinate_mode == "empm"
    assert cfg.mpm.config.grid_size == 100
    assert cfg.mpm.config.fixed_particle_volume == pytest.approx(1e-5)
    assert cfg.frame_dt == pytest.approx(0.01)
    assert cfg.renderer.config.near_plane == pytest.approx(0.001)
    assert cfg.loss.components.physics.config.variance_floor == pytest.approx(0.01)
    assert cfg.loss.components.perceptual.config.max_resolution == 128
    assert cfg.loss.components.trajectory.config.normalize_by_target_motion is True
    assert cfg.loss.components.chamfer.config.normalize_by_object_scale is True
    assert cfg.trainer.config.e_grad_clip_norm == pytest.approx(1.0)
    assert cfg.trainer.config.nu_grad_clip_norm == pytest.approx(1.0)
    assert cfg.trainer.config.normalize_material_gradients is True


def test_hydra_groups_are_swappable() -> None:
    cfg = compose_cfg(
        overrides=["backend=splatt3r", "datasets=all", "dataloader=all"]
    )
    assert cfg.backend.name == "splatt3r"
    assert set(cfg.datasets) == {"physassets", "empm", "deform360"}
    assert set(cfg.dataloader.batch_sizes) == {"physassets", "empm", "deform360"}


def test_module_factory_rejects_untrusted_target() -> None:
    cfg = compose_cfg()
    factory = ModuleFactory(cfg)
    with pytest.raises(ValueError, match="not allowlisted"):
        factory._instantiate(OmegaConf.create({"_target_": "builtins.eval"}))


def test_optimizer_uses_separate_material_and_gaussian_groups() -> None:
    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backend = nn.Module()
            self.backend.model = nn.Module()
            self.backend.model.E_token_decoder = nn.Linear(1, 1)
            self.backend.model.nu_token_decoder = nn.Linear(1, 1)
            self.backend.model.dpt_head = nn.Linear(1, 1)

    cfg = compose_cfg(config_name="overfit10", overrides=["device=cpu"])
    optimizer = ModuleFactory(cfg).create_optimizer(ToyModel())
    lrs = {group["group_name"]: group["lr"] for group in optimizer.param_groups}
    assert lrs["youngs_modulus"] == pytest.approx(1e-5)
    assert lrs["poisson_ratio"] == pytest.approx(1e-5)
    assert lrs["gaussian"] == pytest.approx(1e-4)


def test_overfit_config_disables_stochastic_training(tmp_path) -> None:
    del tmp_path
    cfg = compose_cfg(config_name="overfit10")
    assert cfg.datasets.deform360.max_samples == 10
    assert cfg.datasets.deform360.cache_samples is True
    assert cfg.dataloader.config.shuffle is False
    assert cfg.dataloader.config.num_workers == 0
    assert cfg.dataloader.config.persistent_workers is False
    assert cfg.dataloader.batch_sizes.deform360 == 10
    assert cfg.optimizer.weight_decay == 0.0
    assert cfg.trainer.config.use_amp is True
    assert cfg.trainer.config.deterministic is True
    assert cfg.trainer.config.expected_overfit_samples == 10
    assert cfg.trainer.config.require_overfit_target is True
    assert cfg.mpm.config.cache_particle_selection is True
    assert cfg.rollout_frames == 2


def test_pretraining_ablation_configs_are_distinct() -> None:
    full = compose_cfg(config_name="overfit10_full_pretrained")
    backbone = compose_cfg(config_name="overfit10_backbone_pretrained")
    assert full.backend.checkpoint_scope == "full"
    assert backbone.backend.checkpoint_scope == "backbone_pretrained"
    assert full.mpm.config.grid_size == backbone.mpm.config.grid_size == 100
    assert full.mpm == backbone.mpm

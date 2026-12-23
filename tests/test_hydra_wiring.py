from __future__ import annotations

import pytest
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
    assert cfg.mpm.config.E_log10_mean == pytest.approx(7.387210)
    assert cfg.renderer.config.near_plane == pytest.approx(0.001)
    assert cfg.loss.components.physics.config.variance_floor == pytest.approx(0.01)
    assert cfg.trainer.config.physics_grad_clip_norm == pytest.approx(1.0)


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


def test_overfit_config_disables_stochastic_training(tmp_path) -> None:
    del tmp_path
    cfg = compose_cfg(config_name="overfit10")
    assert cfg.datasets.deform360.max_samples == 10
    assert cfg.dataloader.config.shuffle is False
    assert cfg.dataloader.config.num_workers == 0
    assert cfg.dataloader.config.persistent_workers is False
    assert cfg.optimizer.weight_decay == 0.0
    assert cfg.trainer.config.use_amp is False
    assert cfg.trainer.config.deterministic is True
    assert cfg.trainer.config.expected_overfit_samples == 10
    assert cfg.trainer.config.require_overfit_target is True

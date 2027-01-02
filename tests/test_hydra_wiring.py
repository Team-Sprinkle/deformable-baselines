from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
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
    assert cfg.mpm.config.material_parameterization == "empm_E_nu"
    assert cfg.mpm.config.nu_max == pytest.approx(0.45)
    assert cfg.mpm.config.dx_m == pytest.approx(0.01)
    # Whatever a dataset recorded must reach the simulator through batch["scene"].
    assert not any(word in key for key in cfg.mpm.config for word in ("deform360", "gravity", "frame_dt", "controller"))
    assert cfg.datasets.deform360.include_scene is True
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


@pytest.mark.parametrize("backend", ["disabled", "physgm"])
def test_empm_solver_switch_preserves_the_shared_graph(backend) -> None:
    overrides = [f"backend={backend}"]
    default = compose_cfg("empm_deform360", overrides)
    native = compose_cfg("empm_deform360", [*overrides, "mpm=empm_native"])
    default_values = OmegaConf.to_container(default, resolve=True)
    native_values = OmegaConf.to_container(native, resolve=True)
    assert default_values.pop("mpm")["config"]["_target_"].endswith(".EMPMSimulatorConfig")
    native_solver = native_values.pop("mpm")["config"]
    assert native_solver["_target_"].endswith(".NativeEMPMSimulatorConfig")
    assert native_solver["frame_dt"] == pytest.approx(0.01) and native_solver["deform360_contact_distance_m"] == pytest.approx(0.003)
    assert native_values == default_values

    native = compose_cfg("empm_deform360", [
        "backend=physgm", "mpm=empm_native", "mpm.gaussian_rollout=true",
    ])
    simulator = ModuleFactory(native)._instantiate(native.mpm)
    assert type(simulator.tracked).__name__ == type(simulator.gaussian).__name__ == "NativeEMPMSimulator"


def test_shared_empm_graph_switches_only_material_provider(monkeypatch) -> None:
    class Sequences:
        sequence_ids = ("sample_a", "sample_b")

    off_cfg = compose_cfg("empm_deform360", ["device=cpu", "+mpm.fixed_nu=0.3"])
    on_cfg = compose_cfg("empm_deform360", ["device=cpu", "backend=physgm", "+mpm.fixed_nu=0.3"])
    for config in (off_cfg, on_cfg):
        assert config.mpm.gaussian_rollout is False
    off_factory, on_factory = ModuleFactory(off_cfg), ModuleFactory(on_cfg)
    for factory in (off_factory, on_factory):
        monkeypatch.setattr(factory, "create_datasets", lambda: {"deform360": Sequences()})
        monkeypatch.setattr(factory, "create_dataloader", lambda datasets: ())
    backend = nn.Linear(1, 1)
    monkeypatch.setattr(on_factory, "create_backend", lambda device: backend)

    off = off_factory.create_training_components()
    on = on_factory.create_training_components()
    assert off.backend is None and on.backend is backend
    assert type(off.model) is type(on.model)
    assert type(off.mpm) is type(on.mpm)
    assert off.mpm.tracked.config == on.mpm.tracked.config
    assert off.mpm.gaussian is None and on.mpm.gaussian is None
    assert off.renderer is None and on.renderer is None
    material = off.mpm.material_head({"dataset_name": ["deform360"], "sequence_id": ["sample_b"]})
    assert material["empm_nu"].item() == pytest.approx(0.3)
    material["empm_E_mpa"].sum().backward()
    assert list(off.mpm.material_head.E_head.values())[0].grad is None
    assert list(off.mpm.material_head.E_head.values())[1].grad is not None


@pytest.mark.parametrize("release_warp_tape", [False, True])
def test_native_empm_keeps_episode_splits_and_replays_fitted_parameters(
    tmp_path, monkeypatch, release_warp_tape
) -> None:
    cfg = compose_cfg(config_name="empm_native_reference", overrides=[f"repo_root={tmp_path}"])
    cfg.empm_native.sequence_root = str(tmp_path / "sequences")
    cfg.empm_native.max_samples = 1
    cfg.empm_native.release_warp_tape = release_warp_tape
    factory = ModuleFactory(cfg)
    monkeypatch.setattr(factory, "create_backend", lambda *_: pytest.fail("PhysGM loaded"))
    trainer = factory.create_trainer()
    configs = trainer.source_root / "configs"
    configs.mkdir(parents=True)
    experiments = [{"case_name": "first", "category": "rope"}, {"case_name": "second"}]
    (configs / "experiments.yaml").write_text(yaml.safe_dump({"experiments": experiments}))
    (trainer.source_root / "scripts").mkdir()
    sequence = trainer.sequence_root / "first"
    sequence.mkdir(parents=True)
    for filename in ("final_data.pkl", "calibrate.pkl", "metadata.json"):
        (sequence / filename).touch()
    split = {"train": [0, 41], "test": [41, 59]}
    (sequence / "split.json").write_text(json.dumps(split))

    calls = []

    def run(args, *, cwd, env, check):
        assert cwd.joinpath("configs").resolve() == configs
        launch = yaml.safe_load(Path(args[-1]).read_text())
        assert launch["experiments"] == experiments[:1]
        root = Path(launch["data_path"])
        input_split = root / "data" / "different_types" / "first" / "split.json"
        assert json.loads(input_split.read_text()) == split
        name = Path(args[-3]).name
        assert (Path(args[1]).name == "empm_native.py") == (
            release_warp_tape and name == "train_empm.py"
        )
        calls.append(name)
        case_dir = root / "experiments" / "first"
        fitted = case_dir / "train" / "optimal_param.pt"
        if name == "train_empm.py":
            fitted.parent.mkdir(parents=True)
            fitted.touch()
        else:
            assert (case_dir / "best_model_param.pt").resolve() == fitted

    monkeypatch.setattr("joint_training.empm_native.subprocess.run", run)
    trainer.fit(resolved_config=cfg)
    assert calls == ["train_empm.py", "test_empm.py"]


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
    assert cfg.datasets.deform360.max_samples == 5
    assert cfg.datasets.deform360.cache_samples is True
    assert cfg.dataloader.config.shuffle is False
    assert cfg.dataloader.config.num_workers == 0
    assert cfg.dataloader.config.persistent_workers is False
    assert cfg.dataloader.batch_sizes.deform360 == 5
    assert cfg.optimizer.weight_decay == 0.0
    assert cfg.trainer.config.use_amp is True
    assert cfg.trainer.config.deterministic is True
    assert cfg.trainer.config.expected_overfit_samples == 5
    assert cfg.trainer.config.require_overfit_target is True
    assert cfg.mpm.config.cache_particle_selection is True
    assert cfg.rollout_frames == 2


def test_pretraining_ablation_configs_are_distinct() -> None:
    full = compose_cfg(config_name="overfit10_full_pretrained")
    backbone = compose_cfg(config_name="overfit10_backbone_pretrained")
    assert full.backend.checkpoint_scope == "full"
    assert backbone.backend.checkpoint_scope == "backbone_pretrained"
    assert full.mpm == backbone.mpm


def test_known_materials_reach_the_simulator_by_sequence() -> None:
    import torch
    from joint_training.empm_simulator import EMPMSimulatorConfig, KnownEMPMMaterial

    cfg = compose_cfg(config_name="overfit5_known_materials", overrides=["device=cpu"])
    table = OmegaConf.to_container(cfg.mpm.known_materials, resolve=True)
    head = KnownEMPMMaterial(EMPMSimulatorConfig(), table)
    batch = {"dataset_name": ["empm", "deform360"], "sequence_id": ["double_stretch_dough_test", "001-rope/episode_4"],
             "scene": {"intervals_s": torch.ones(2, 1)}}
    out = head(batch)
    torch.testing.assert_close(out["empm_E_mpa"], torch.tensor([0.165, 0.1155]))
    torch.testing.assert_close(out["empm_table_friction"], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(out["empm_yield_stress_pa"], torch.tensor([150.0, torch.inf]))
    torch.testing.assert_close(out["empm_viscosity_pa_s"], torch.tensor([3000.0, 0.0]))
    torch.testing.assert_close(out["empm_density"], torch.tensor([1100.0, 700.0]))
    torch.testing.assert_close(out["empm_nu"], torch.tensor([0.3, 0.3]))
    assert ((out["empm_kept_bend"] >= 0) & (out["empm_kept_bend"] <= 1)).all()
    del table["empm"]["double_stretch_dough_test"]["nu"]
    with pytest.raises(ValueError, match="needs exactly"):
        KnownEMPMMaterial(EMPMSimulatorConfig(), table)
    batch["sequence_id"][0] = "unknown"
    with pytest.raises(KeyError, match="No known material"):
        head(batch)


def test_each_dataset_brings_its_own_contact_values() -> None:
    from dataclasses import fields
    from joint_training.data.deform360_scene import Deform360SceneConfig
    from joint_training.data.empm import EMPMSceneConfig

    cfg = compose_cfg(overrides=["device=cpu", "datasets=all", "datasets.deform360.scene.table_friction=0.4"])
    assert not {"surface_friction", "plane_friction"} & set(cfg.mpm.config)
    for name, config in (("deform360", Deform360SceneConfig), ("empm", EMPMSceneConfig)):
        assert set(cfg.datasets[name].scene) == {field.name for field in fields(config)}
    assert Deform360SceneConfig(**cfg.datasets.deform360.scene).table_friction == 0.4
    written = OmegaConf.to_container(compose_cfg(overrides=["device=cpu", "datasets=all"]).datasets.deform360.scene, resolve=True)
    assert (written["pads_from"], written["touch_from"]) == (Deform360SceneConfig.pads_from, Deform360SceneConfig.touch_from) == ("markers", "tactile")
    assert EMPMSceneConfig(**cfg.datasets.empm.scene).hand_piece_m == EMPMSceneConfig().hand_piece_m


def test_the_total_lagrangian_solver_is_the_default() -> None:
    from joint_training.empm_simulator import EMPMSimulatorConfig

    mpm = compose_cfg(overrides=["device=cpu"]).mpm.config
    assert mpm.total_lagrangian is EMPMSimulatorConfig.total_lagrangian is True
    assert (mpm.self_contact, mpm.start_in_equilibrium, mpm.body_contact, mpm.cfl, mpm.measured_step) == (True, False, "follow", 0.45, True)
    assert EMPMSimulatorConfig.measured_step


def test_the_density_of_every_overfitted_object_comes_from_the_config() -> None:
    import torch

    cfg = compose_cfg(config_name="overfit5_learned_material", overrides=["device=cpu"])
    mpm = ModuleFactory(cfg)._instantiate(cfg.mpm)
    backend = {"E_mu": torch.zeros(2, 1), "nu_mu": torch.zeros(2, 1), "phys_logits": torch.zeros(2, 14), "pixel_features": torch.zeros(2, 3, mpm.material_head.config.pixel_feature_dim)}
    batch = {"dataset_name": ["deform360"] * 2, "sequence_id": ["006-fur/episode_3", "163-bear/episode_5"]}
    torch.testing.assert_close(mpm.material(backend, batch)["empm_density"], torch.tensor([150.0, 100.0]))
    batch["sequence_id"][0] = "unknown"
    with pytest.raises(KeyError, match="No known density"):
        mpm.material(backend, batch)


def test_every_material_value_can_come_from_the_dataset_or_be_predicted_for_every_point() -> None:
    from joint_training.data.material import MaterialTable

    off = [f"mpm.config.{name}_per_point=false" for name in ("E", "nu", "density", "yield")]
    for overrides, heads in (([], 4), (off[1:], 1), (off, 0), (["mpm.config.total_lagrangian=false"], 4)):
        cfg = compose_cfg(config_name="overfit5_per_particle_material", overrides=["device=cpu", *overrides])
        mpm = ModuleFactory(cfg)._instantiate(cfg.mpm)
        assert mpm.dataset_material and len({name.split(".")[0] for name, _ in mpm.material_head.named_parameters()}) == heads
        assert mpm.gaussian.config.total_lagrangian is (not overrides or "total_lagrangian" not in overrides[0])
    table = MaterialTable(OmegaConf.to_container(cfg.datasets.deform360.materials, resolve=True))
    learned = compose_cfg(config_name="overfit5_learned_material").mpm.known_density.deform360
    assert {name: float(table[name]["density_kg_m3"]) for name in table.values} == dict(learned)
    groups = ModuleFactory(cfg).create_optimizer(torch.nn.ModuleDict({"mpm": mpm})).param_groups
    assert {group["group_name"]: group["lr"] for group in groups} == {"youngs_modulus": 0.001, "poisson_ratio": 0.001, "density": 0.001, "yield_stress": 0.001}

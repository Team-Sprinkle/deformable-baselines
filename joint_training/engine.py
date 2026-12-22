"""Hydra composition and ordered dependency injection for joint training."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import hydra.utils
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from .backends import PhysGMBackend


CONFIGS_DIR = str(
    (Path(__file__).resolve().parent.parent / "configs" / "joint_training" / "hydra").absolute()
)
ALLOWED_TARGET_PREFIXES = ("joint_training.", "torch.optim.")


def compose_cfg(
    config_name: str = "train", overrides: list[str] | None = None
) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
        return compose(config_name=config_name, overrides=overrides or [])


@dataclass
class TrainingComponents:
    datasets: Mapping[str, Any]
    dataloader: Any
    backend: torch.nn.Module
    mpm: torch.nn.Module
    renderer: torch.nn.Module
    loss: torch.nn.Module
    validator: Any
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    trainer: Any


class ModuleFactory:
    """Instantiate leaf modules while explicitly wiring shared dependencies."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        torch.manual_seed(int(cfg.get("seed", 0)))

    def _validate_targets(self, node: Any) -> None:
        if isinstance(node, DictConfig):
            target = node.get("_target_")
            if target is not None and not str(target).startswith(
                ALLOWED_TARGET_PREFIXES
            ):
                raise ValueError(f"Hydra target is not allowlisted: {target}")
            for value in node.values():
                self._validate_targets(value)
        elif isinstance(node, Mapping):
            target = node.get("_target_")
            if target is not None and not str(target).startswith(
                ALLOWED_TARGET_PREFIXES
            ):
                raise ValueError(f"Hydra target is not allowlisted: {target}")
            for value in node.values():
                self._validate_targets(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                self._validate_targets(value)

    def _instantiate(self, node: Any, **kwargs):
        self._validate_targets(node)
        return hydra.utils.instantiate(node, **kwargs)

    def create_datasets(self) -> dict[str, Any]:
        return {
            name: self._instantiate(dataset_cfg)
            for name, dataset_cfg in self.cfg.datasets.items()
        }

    def create_dataloader(self, datasets: Mapping[str, Any]):
        return self._instantiate(self.cfg.dataloader, datasets=datasets)

    def create_backend(self, device: torch.device) -> torch.nn.Module:
        if self.cfg.backend.name != "physgm":
            raise NotImplementedError(
                "Splatt3R source/checkpoint adapter is not installed yet"
            )
        source_root = Path(self.cfg.backend.source_root).resolve()
        sys.path.insert(0, str(source_root))
        import yaml
        from easydict import EasyDict as edict
        from model.physgm import PhysGM  # type: ignore[import-not-found]

        model_config = edict(
            yaml.safe_load(Path(self.cfg.backend.model_config).read_text())
        )
        model = PhysGM(model_config, device).to(device)
        checkpoint = torch.load(
            self.cfg.backend.checkpoint, map_location="cpu", weights_only=False
        )
        model.load_state_dict(
            checkpoint.get("model", checkpoint),
            strict=bool(self.cfg.backend.checkpoint_strict),
        )
        prefixes = tuple(self.cfg.backend.trainable_prefixes)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(prefixes))
        model.dinov3_extractor.model.eval()
        return PhysGMBackend(model)

    def create_optimizer(self, model: torch.nn.Module):
        self._validate_targets(self.cfg.optimizer)
        optimizer_class = hydra.utils.get_class(self.cfg.optimizer._target_)
        kwargs = {
            key: value
            for key, value in OmegaConf.to_container(
                self.cfg.optimizer, resolve=True
            ).items()
            if not key.startswith("_")
        }
        parameters = [p for p in model.parameters() if p.requires_grad]
        return optimizer_class(parameters, **kwargs)

    def create_training_components(self) -> TrainingComponents:
        device = torch.device(self.cfg.device)
        datasets = self.create_datasets()
        dataloader = self.create_dataloader(datasets)
        backend = self.create_backend(device)
        mpm = self._instantiate(self.cfg.mpm)
        renderer = self._instantiate(self.cfg.renderer)
        loss = self._instantiate(self.cfg.loss)
        validator = self._instantiate(self.cfg.validator)
        model = self._instantiate(
            self.cfg.model,
            backend=backend,
            mpm=mpm,
            dynamic_renderer=renderer,
            loss_module=loss,
            validator=validator,
        )
        optimizer = self.create_optimizer(model)
        trainer = self._instantiate(
            self.cfg.trainer,
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
        )
        return TrainingComponents(
            datasets=datasets,
            dataloader=dataloader,
            backend=backend,
            mpm=mpm,
            renderer=renderer,
            loss=loss,
            validator=validator,
            model=model,
            optimizer=optimizer,
            trainer=trainer,
        )

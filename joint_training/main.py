"""Compose trusted Hydra configs and launch modular joint training."""

from __future__ import annotations

import sys

from omegaconf import OmegaConf

from .engine import ModuleFactory, compose_cfg


def main() -> None:
    config_name = "train"
    overrides = []
    print_config = False
    for argument in sys.argv[1:]:
        if argument == "--cfg":
            print_config = True
        elif argument.startswith("config_name="):
            config_name = argument.split("=", 1)[1]
        elif not argument.startswith("--") and "=" in argument:
            overrides.append(argument)
    cfg = compose_cfg(config_name=config_name, overrides=overrides)
    if print_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    components = ModuleFactory(cfg).create_training_components()
    components.trainer.fit(resolved_config=cfg)


if __name__ == "__main__":
    main()

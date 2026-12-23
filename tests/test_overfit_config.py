from __future__ import annotations

from pathlib import Path

import yaml


def test_physgm_overfit_model_config_has_no_random_regularization() -> None:
    path = Path(__file__).parents[1] / "configs/physgm/train_overfit.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["use_amp"] is False
    assert config["use_tf32"] is False
    transformer = config["model"]["transformer"]
    assert transformer["drop"] == 0.0
    assert transformer["attn_drop"] == 0.0
    assert transformer["drop_path"] == 0.0
    gaussians = config["model"]["gaussians"]
    assert gaussians["prune_ratio"] == 0.0
    assert gaussians["random_ratio"] == 0.0
    assert config["training"]["weight_decay"] == 0.0
    assert config["training"]["num_workers"] == 0

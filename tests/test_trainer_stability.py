from __future__ import annotations

import torch
from torch import nn

from joint_training.trainer import UnifiedTrainer, UnifiedTrainerConfig


class _Heads(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.E_token_decoder = nn.Linear(1, 1, bias=False)
        self.nu_token_decoder = nn.Linear(1, 1, bias=False)
        self.dpt_head = nn.Linear(1, 1, bias=False)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backend = nn.Module()
        self.backend.model = _Heads()


def test_material_heads_are_normalized_and_clipped_independently() -> None:
    model = _Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    trainer = UnifiedTrainer(
        model,
        dataloader=[],
        optimizer=optimizer,
        config=UnifiedTrainerConfig(device="cpu"),
    )
    model.backend.model.E_token_decoder.weight.grad = torch.tensor([[1e6]])
    model.backend.model.nu_token_decoder.weight.grad = torch.tensor([[1e-6]])
    model.backend.model.dpt_head.weight.grad = torch.tensor([[2.0]])

    groups = trainer._gradient_parameter_groups()
    raw, scales, clipped = trainer._normalize_and_clip_gradients(groups)

    assert torch.isclose(raw["youngs_modulus"], torch.tensor(1e6))
    assert torch.isclose(raw["poisson_ratio"], torch.tensor(1e-6))
    assert scales["youngs_modulus"] < 1e-5
    assert scales["poisson_ratio"] == 100.0
    assert clipped["youngs_modulus"] <= 1.0
    assert clipped["poisson_ratio"] <= 1.0
    assert clipped["gaussian"] == 2.0
    for parameter in model.parameters():
        assert parameter.grad is None or torch.isfinite(parameter.grad).all()


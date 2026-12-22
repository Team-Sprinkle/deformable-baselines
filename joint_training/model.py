"""Wrapper model that owns PhysGM and consumes the full unified batch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .data.mixture import extract_physgm_batch


@dataclass(frozen=True)
class UnifiedLossWeights:
    rendering: float = 1.0
    opacity: float = 0.1
    material: float = 0.1
    youngs_modulus: float = 0.01
    poisson_ratio: float = 0.01


def _batch_mask(
    batch: Mapping[str, Any], key: str, *, batch_size: int, device: torch.device
) -> torch.Tensor:
    supervision = batch.get("supervision")
    if not isinstance(supervision, Mapping) or key not in supervision:
        raise KeyError(f"Unified batch supervision is missing {key!r}")
    mask = torch.as_tensor(supervision[key], dtype=torch.bool, device=device).reshape(-1)
    if mask.numel() != batch_size:
        raise ValueError(
            f"supervision.{key} has {mask.numel()} values for batch size {batch_size}"
        )
    return mask


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 1 or values.shape != mask.shape:
        raise ValueError("Masked loss values and mask must both have shape (B,)")
    if mask.any():
        return values[mask].mean()
    return values.sum() * 0.0


class UnifiedLossRouter(nn.Module):
    """Route rendering and PhysGM-label losses using supervision masks."""

    def __init__(self, weights: UnifiedLossWeights | None = None):
        super().__init__()
        self.weights = weights or UnifiedLossWeights()

    def forward(
        self,
        physgm_output: Mapping[str, Any],
        batch: Mapping[str, Any],
        simulation_output: Mapping[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        del simulation_output  # Reserved for the EMPM/MPM trajectory-loss stage.
        renderings = physgm_output.get("renderings")
        if not isinstance(renderings, torch.Tensor):
            raise KeyError("PhysGM output is missing tensor 'renderings'")
        target = batch.get("test_images")
        if not isinstance(target, torch.Tensor):
            raise KeyError("Unified batch is missing tensor 'test_images'")
        if renderings.shape != target.shape:
            raise ValueError(
                f"Rendering/target shape mismatch: {renderings.shape} vs {target.shape}"
            )
        batch_size = renderings.shape[0]
        device = renderings.device
        rendering_mask = _batch_mask(
            batch, "has_rendering", batch_size=batch_size, device=device
        )
        physics_mask = _batch_mask(
            batch, "has_physics_label", batch_size=batch_size, device=device
        )

        target_rgb = target[:, :, :3]
        target_alpha = target[:, :, 3:4]
        target_composited = target_rgb * target_alpha + (1.0 - target_alpha)
        pred_rgb = renderings[:, :, :3]
        pred_alpha = renderings[:, :, 3:4]
        reduce_dims = tuple(range(1, renderings.ndim))
        rendering_per_sample = (pred_rgb - target_composited).square().mean(
            dim=reduce_dims
        )
        opacity_per_sample = (pred_alpha - target_alpha).square().mean(
            dim=reduce_dims
        )
        rendering_loss = _masked_mean(rendering_per_sample, rendering_mask)
        opacity_loss = _masked_mean(opacity_per_sample, rendering_mask)

        zero = renderings.sum() * 0.0
        material_loss = zero
        e_loss = zero
        nu_loss = zero
        if physics_mask.any():
            material_logits = physgm_output.get("phys_logits")
            e_mu = physgm_output.get("E_mu")
            e_var = physgm_output.get("E_var")
            nu_mu = physgm_output.get("nu_mu")
            nu_var = physgm_output.get("nu_var")
            required = {
                "phys_logits": material_logits,
                "E_mu": e_mu,
                "E_var": e_var,
                "nu_mu": nu_mu,
                "nu_var": nu_var,
            }
            missing = [name for name, value in required.items() if not isinstance(value, torch.Tensor)]
            if missing:
                raise KeyError(f"PhysGM output is missing physics tensors: {missing}")

            material_target = torch.as_tensor(
                batch["physical_class"], dtype=torch.long, device=device
            ).reshape(batch_size)
            material_one_hot = F.one_hot(
                material_target, num_classes=material_logits.shape[-1]
            ).to(material_logits.dtype)
            material_per_sample = F.binary_cross_entropy_with_logits(
                material_logits, material_one_hot, reduction="none"
            ).mean(dim=-1)
            material_loss = _masked_mean(material_per_sample, physics_mask)

            e_target = torch.as_tensor(batch["E"], device=device).reshape(batch_size)
            nu_target = torch.as_tensor(batch["nu"], device=device).reshape(batch_size)
            e_per_sample = self._regression_loss(e_mu, e_var, e_target)
            nu_per_sample = self._regression_loss(nu_mu, nu_var, nu_target)
            e_loss = _masked_mean(e_per_sample, physics_mask)
            nu_loss = _masked_mean(nu_per_sample, physics_mask)

        total = (
            self.weights.rendering * rendering_loss
            + self.weights.opacity * opacity_loss
            + self.weights.material * material_loss
            + self.weights.youngs_modulus * e_loss
            + self.weights.poisson_ratio * nu_loss
        )
        return {
            "rendering_loss": rendering_loss,
            "opacity_loss": opacity_loss,
            "material_loss": material_loss,
            "E_loss": e_loss,
            "nu_loss": nu_loss,
            "total_loss": total,
        }

    @staticmethod
    def _regression_loss(
        mean: torch.Tensor, variance: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        mean = mean.float().reshape(target.shape)
        variance = variance.float().reshape(target.shape).clamp_min(1e-2)
        target = target.float()
        nll = (
            0.5 * math.log(2.0 * math.pi)
            + 0.5 * torch.log(variance)
            + 0.5 * (target - mean).square() / variance
        ).clamp_max(100.0)
        return nll + (mean - target).square()


class UnifiedPhysGMModel(nn.Module):
    """Own PhysGM while retaining the complete unified batch for later stages.

    ``test_images`` is intentionally withheld from the wrapped PhysGM call.
    PhysGM still renders from ``test_intr``/``test_c2ws``, but its unconditional
    internal losses cannot train on placeholder physics labels. All losses are
    computed by ``loss_router`` using the unified supervision flags.
    """

    def __init__(
        self,
        physgm: nn.Module,
        *,
        simulator: nn.Module | None = None,
        loss_router: nn.Module | None = None,
    ):
        super().__init__()
        self.physgm = physgm
        self.simulator = simulator
        self.loss_router = loss_router or UnifiedLossRouter()

    def forward(
        self, batch: Mapping[str, Any], *, compute_loss: bool = True
    ) -> dict[str, Any]:
        physgm_input = extract_physgm_batch(batch)
        physgm_input = dict(physgm_input)
        physgm_input.pop("test_images")
        physgm_output = self.physgm(physgm_input)
        if not isinstance(physgm_output, Mapping):
            raise TypeError("Wrapped PhysGM must return a mapping")

        simulation_output = None
        if self.simulator is not None:
            trajectory_flag = batch.get("supervision", {}).get("has_trajectory")
            if trajectory_flag is not None and torch.as_tensor(trajectory_flag).any():
                simulation_output = self.simulator(physgm_output, batch)

        losses = None
        if compute_loss:
            losses = self.loss_router(physgm_output, batch, simulation_output)
        return {
            "physgm": physgm_output,
            "simulation": simulation_output,
            "loss": losses,
            "dataset_name": batch.get("dataset_name"),
        }

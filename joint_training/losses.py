"""Composition-only unified training loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from .loss_components import (
    ChamferTrajectoryLoss,
    DynamicRenderingLoss,
    DynamicLPIPSLoss,
    MaterialRegularityLoss,
    PhysicsLabelLoss,
    TrackedTrajectoryLoss,
    _zero,
)


@dataclass(frozen=True)
class PostMPMLossWeights:
    trajectory: float = 1.0
    chamfer: float = 0.0
    dynamic_rendering: float = 1.0
    dynamic_opacity: float = 0.1
    dynamic_lpips: float = 0.1
    material: float = 0.1
    youngs_modulus: float = 0.01
    poisson_ratio: float = 0.01
    material_neighbour: float = 0.005
    material_size: float = 0.002

    def by_loss_name(self) -> dict[str, float]:
        return {
            "trajectory_loss": self.trajectory,
            "chamfer_loss": self.chamfer,
            "dynamic_rendering_loss": self.dynamic_rendering,
            "dynamic_opacity_loss": self.dynamic_opacity,
            "dynamic_lpips_loss": self.dynamic_lpips,
            "material_loss": self.material,
            "E_loss": self.youngs_modulus,
            "nu_loss": self.poisson_ratio,
            "material_neighbour_loss": self.material_neighbour,
            "material_size_loss": self.material_size,
        }


class UnifiedTrainingLoss(nn.Module):
    """Call independent loss modules and combine their scalar outputs."""

    def __init__(
        self,
        components: Mapping[str, nn.Module] | None = None,
        weights: PostMPMLossWeights | Mapping[str, float] | None = None,
    ):
        super().__init__()
        if isinstance(components, PostMPMLossWeights) and weights is None:
            weights = components
            components = None
        if components is None:
            components = {
                "trajectory": TrackedTrajectoryLoss(),
                "chamfer": ChamferTrajectoryLoss(),
                "rendering": DynamicRenderingLoss(),
                "perceptual": DynamicLPIPSLoss(),
                "physics": PhysicsLabelLoss(),
                "material": MaterialRegularityLoss(),
            }
        modules = {str(name): module for name, module in components.items()}
        if any(not isinstance(module, nn.Module) for module in modules.values()):
            raise TypeError("Every training-loss component must be nn.Module")
        self.components = nn.ModuleDict(modules)
        if weights is None:
            weights = PostMPMLossWeights()
        self.weights = (
            weights.by_loss_name()
            if isinstance(weights, PostMPMLossWeights)
            else {str(name): float(value) for name, value in weights.items()}
        )

    def forward(
        self,
        backend_output: Mapping[str, Any],
        mpm_output: Mapping[str, Any] | None,
        batch: Mapping[str, Any],
    ) -> dict[str, torch.Tensor]:
        losses: dict[str, torch.Tensor] = {}
        for component_name, component in self.components.items():
            component_losses = component(backend_output, mpm_output, batch)
            for loss_name, value in component_losses.items():
                if loss_name in losses:
                    raise KeyError(
                        f"Duplicate loss {loss_name!r} from component {component_name}"
                    )
                if not isinstance(value, torch.Tensor) or value.numel() != 1:
                    raise TypeError(f"Loss {loss_name} must be a scalar tensor")
                losses[loss_name] = value
        zero = _zero(backend_output, mpm_output)
        total = zero
        for loss_name, value in losses.items():
            weight = self.weights.get(loss_name, 1.0)
            if weight != 0.0:
                total = total + weight * value
        losses["total_loss"] = total
        return losses


PostMPMLossRouter = UnifiedTrainingLoss

"""Unified model orchestration independent from data and loss implementations."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .backends import validate_backend_output
from .losses import UnifiedTrainingLoss


class UnifiedModelWrapper(nn.Module):
    """Compose perception backend, differentiable MPM, renderer, and loss."""

    def __init__(
        self,
        backend: nn.Module | None,
        *,
        mpm: nn.Module | None = None,
        simulator: nn.Module | None = None,
        dynamic_renderer: nn.Module | None = None,
        loss_module: nn.Module | None = None,
        loss_router: nn.Module | None = None,
        validator: Any | None = None,
    ):
        super().__init__()
        if loss_module is not None and loss_router is not None:
            raise ValueError("Pass loss_module or legacy loss_router, not both")
        if mpm is not None and simulator is not None:
            raise ValueError("Pass mpm or legacy simulator, not both")
        if mpm is None and simulator is None:
            raise ValueError("DifferentiableMPM module is required")
        self.backend = backend
        self.mpm = mpm or simulator
        self.simulator = self.mpm
        self.dynamic_renderer = dynamic_renderer
        self.loss_module = loss_module or loss_router or UnifiedTrainingLoss()
        self.loss_router = self.loss_module
        self.validator = validator

    def forward(
        self, batch: Mapping[str, Any], *, compute_loss: bool = True
    ) -> dict[str, Any]:
        validation = {}
        if self.validator is not None:
            validation["batch"] = self.validator.validate_batch(batch)
        supervision = batch.get("supervision", {})
        has_trajectory = torch.as_tensor(
            supervision.get("has_trajectory", False)
        ).any()
        if self.backend is None:
            if not has_trajectory:
                raise ValueError("Direct EMPM requires observed 3D trajectories")
            backend_output = {}
            points = batch["rollout"]["object_points_m"]
        else:
            backend_output = self.backend(batch)
            validate_backend_output(backend_output)
            points = backend_output["gaussians"]["xyz"]
            if self.validator is not None:
                validation["perception"] = self.validator.validate_perception(backend_output)
                self.validator.attach_perception_gradient_hooks(backend_output)
        has_dynamic_images = isinstance(batch.get("dynamic", {}).get("images"), torch.Tensor)
        simulation_output = None
        if has_trajectory or has_dynamic_images:
            if points.is_cuda:
                torch.cuda.empty_cache()
            simulation_output = self.mpm(backend_output, batch)
            if not isinstance(simulation_output, Mapping):
                raise TypeError("DifferentiableMPM must return a mapping")
            simulation_output = dict(simulation_output)
            if self.validator is not None:
                validation["mpm"] = self.validator.validate_mpm(simulation_output)
                self.validator.attach_mpm_gradient_hooks(simulation_output)
        if self.dynamic_renderer is not None and simulation_output is not None:
            simulation_output["renderings"] = self.dynamic_renderer(
                backend_output, simulation_output, batch
            )
            if self.validator is not None:
                validation["rendering"] = self.validator.validate_rendering(
                    simulation_output["renderings"]
                )
        losses = (
            self.loss_module(backend_output, simulation_output, batch)
            if compute_loss
            else None
        )
        if self.validator is not None and losses is not None:
            validation["loss"] = self.validator.validate_loss(losses)
        return {
            "backend": backend_output,
            "mpm": simulation_output,
            "simulation": simulation_output,
            "loss": losses,
            "dataset_name": batch.get("dataset_name"),
            "validation": validation,
        }


UnifiedDynamicModel = UnifiedModelWrapper

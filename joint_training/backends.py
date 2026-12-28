"""Configurable geometry backends with one shared output contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .data.mixture import extract_physgm_batch


REQUIRED_BACKEND_OUTPUTS = (
    "gaussians",
    "phys_logits",
    "E_mu",
    "E_var",
    "nu_mu",
    "nu_var",
)


def validate_backend_output(output: Mapping[str, Any]) -> None:
    missing = [key for key in REQUIRED_BACKEND_OUTPUTS if key not in output]
    if missing:
        raise KeyError(f"Geometry backend output is missing: {missing}")
    gaussians = output["gaussians"]
    if not isinstance(gaussians, Mapping) or "xyz" not in gaussians:
        raise KeyError("Geometry backend gaussians must contain 'xyz'")
    if not isinstance(gaussians["xyz"], torch.Tensor):
        raise TypeError("Geometry backend gaussians.xyz must be a tensor")
    for key in REQUIRED_BACKEND_OUTPUTS[1:]:
        if not isinstance(output[key], torch.Tensor):
            raise TypeError(f"Geometry backend output {key} must be a tensor")


class PhysGMBackend(nn.Module):
    """Adapt upstream PhysGM to the common geometry/physics contract."""

    backend_name = "physgm"

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._pixel_features: list[torch.Tensor] = []
        head = getattr(getattr(model, "dpt_head", None), "scratch", None)
        if head is not None:  # what the dense head knows of every pixel before it turns that into Gaussians
            head.output_conv2.register_forward_pre_hook(lambda _, inputs: self._pixel_features.append(inputs[0]))

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self.model, "dinov3_extractor"):
            self.model.dinov3_extractor.model.eval()
        return self

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        inputs = dict(extract_physgm_batch(batch))
        # Rendering supervision belongs after MPM in the dynamic wrapper.
        inputs.pop("test_images")
        self._pixel_features.clear()
        output = self.model(inputs)
        if not isinstance(output, Mapping):
            raise TypeError("PhysGM must return a mapping")
        result = dict(output)
        validate_backend_output(result)
        if self._pixel_features:
            scenes = result["gaussians"]["xyz"].shape[0]
            # (B * V, C, H, W) to (B, V * H * W, C), the order of the Gaussians
            views = [part.view(scenes, -1, *part.shape[1:]) for part in self._pixel_features]
            result["pixel_features"] = torch.cat(views, 1).movedim(2, -1).flatten(1, 3)
            self._pixel_features.clear()
        return result


class CommonPhysicsHead(nn.Module):
    """Predict the PhysGM-compatible material, E, and nu distributions."""

    def __init__(self, feature_dim: int, hidden_dim: int = 256, classes: int = 14):
        super().__init__()
        if feature_dim <= 0 or hidden_dim <= 0 or classes <= 0:
            raise ValueError("Physics-head dimensions must be positive")
        self.norm = nn.LayerNorm(feature_dim)
        self.material = nn.Linear(feature_dim, classes)
        self.E = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2)
        )
        self.nu = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2)
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim == 3:
            features = features.mean(dim=1)
        if features.ndim != 2:
            raise ValueError("Physics features must have shape (B,D) or (B,N,D)")
        features = self.norm(features)
        e_params = self.E(features)
        nu_params = self.nu(features)
        return {
            "phys_logits": self.material(features),
            "E_mu": e_params[:, 0],
            "E_var": F.softplus(e_params[:, 1]) + 1e-2,
            "nu_mu": nu_params[:, 0],
            "nu_var": F.softplus(nu_params[:, 1]) + 1e-2,
        }


class Splatt3RBackend(nn.Module):
    """Adapt an injected Splatt3R implementation to the common contract.

    The injected model must return ``gaussians`` and ``global_features``. This
    avoids coupling joint training to one particular Splatt3R checkout while
    keeping the replacement explicit and testable.
    """

    backend_name = "splatt3r"

    def __init__(self, model: nn.Module, physics_head: nn.Module):
        super().__init__()
        self.model = model
        self.physics_head = physics_head

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        output = self.model(batch)
        if not isinstance(output, Mapping):
            raise TypeError("Splatt3R adapter model must return a mapping")
        if "gaussians" not in output or "global_features" not in output:
            raise KeyError(
                "Splatt3R output must contain 'gaussians' and 'global_features'"
            )
        physics = self.physics_head(output["global_features"])
        result = {**dict(output), **physics}
        validate_backend_output(result)
        return result


@dataclass(frozen=True)
class BackendConfig:
    geometry_backend: str = "physgm"

    def validate(self) -> None:
        if self.geometry_backend not in {"physgm", "splatt3r"}:
            raise ValueError(
                "geometry_backend must be either 'physgm' or 'splatt3r'"
            )


def build_geometry_backend(
    config: BackendConfig,
    *,
    physgm: nn.Module | None = None,
    splatt3r: nn.Module | None = None,
    splatt3r_physics_head: nn.Module | None = None,
) -> nn.Module:
    config.validate()
    if config.geometry_backend == "physgm":
        if physgm is None:
            raise ValueError("physgm model is required for the PhysGM backend")
        return PhysGMBackend(physgm)
    if splatt3r is None or splatt3r_physics_head is None:
        raise ValueError(
            "splatt3r model and splatt3r_physics_head are required for Splatt3R"
        )
    return Splatt3RBackend(splatt3r, splatt3r_physics_head)

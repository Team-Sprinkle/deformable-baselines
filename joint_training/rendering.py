"""Differentiable rendering of post-MPM PhysGM Gaussians."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn


@dataclass(frozen=True)
class DynamicRendererConfig:
    near_plane: float = 0.001
    far_plane: float = 10.0
    background_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    clamp_output: bool = True
    render_mode: str = "RGB"
    rasterize_mode: str = "classic"


class PhysGMDynamicRenderer(nn.Module):
    """Render the complete deformed-Gaussian state produced by MPM.

    Gaussian covariance is transported as ``Sigma_t = F Sigma_0 F^T`` using
    the deformation gradient returned by differentiable EMPM.
    """

    def __init__(self, config: DynamicRendererConfig | None = None):
        super().__init__()
        self.config = config or DynamicRendererConfig()
        if self.config.near_plane <= 0 or self.config.far_plane <= self.config.near_plane:
            raise ValueError("Renderer near/far planes are invalid")
        if self.config.render_mode != "RGB":
            raise ValueError("PhysGMDynamicRenderer currently requires RGB mode")

    def forward(
        self,
        backend_output: Mapping[str, Any],
        simulation_output: Mapping[str, Any],
        batch: Mapping[str, Any],
    ) -> torch.Tensor:
        try:
            from gsplat import rasterization
        except ImportError as exc:
            raise ImportError("PhysGMDynamicRenderer requires gsplat") from exc

        deformed = simulation_output.get("deformed_gaussians")
        dynamic = batch.get("dynamic", {})
        if not isinstance(deformed, Mapping):
            raise KeyError("Dynamic renderer requires MPM-deformed Gaussians")
        xyz = deformed.get("xyz")
        covariance_all = deformed.get("covariance")
        if not isinstance(xyz, torch.Tensor) or not isinstance(
            covariance_all, torch.Tensor
        ):
            raise KeyError("Deformed Gaussians require xyz and covariance")
        if "images" not in dynamic or "intr" not in dynamic or "c2ws" not in dynamic:
            raise KeyError("Dynamic renderer requires dynamic images, intrinsics, and poses")
        batch_size, time_steps, _, _ = xyz.shape
        target_views = dynamic["c2ws"].shape[2]
        height, width = dynamic["images"].shape[-2:]
        outputs = []
        with torch.autocast(device_type="cuda", enabled=False):
            for batch_index in range(batch_size):
                feature = deformed["feature"][batch_index].float()
                opacity = deformed["opacity"][batch_index].float()
                if opacity.min() < 0.0 or opacity.max() > 1.0:
                    opacity = opacity.sigmoid()
                opacity = opacity.squeeze(-1)
                sh_degree = int(round(math.sqrt(feature.shape[-2]) - 1))
                batch_frames = []
                for frame_index in range(time_steps):
                    covariance = covariance_all[batch_index, frame_index].float()
                    c2ws = dynamic["c2ws"][batch_index, frame_index].float()
                    intr = dynamic["intr"][batch_index, frame_index].float()
                    intr_matrix = torch.zeros(
                        target_views, 3, 3, device=xyz.device, dtype=torch.float32
                    )
                    intr_matrix[:, 0, 0] = intr[:, 0]
                    intr_matrix[:, 1, 1] = intr[:, 1]
                    intr_matrix[:, 0, 2] = intr[:, 2]
                    intr_matrix[:, 1, 2] = intr[:, 3]
                    intr_matrix[:, 2, 2] = 1.0
                    rgb, alpha, _ = rasterization(
                        means=xyz[batch_index, frame_index].float(),
                        quats=None,
                        scales=None,
                        opacities=opacity,
                        colors=feature,
                        viewmats=torch.linalg.inv(c2ws),
                        Ks=intr_matrix,
                        width=width,
                        height=height,
                        sh_degree=sh_degree,
                        near_plane=self.config.near_plane,
                        far_plane=self.config.far_plane,
                        render_mode=self.config.render_mode,
                        backgrounds=None,
                        covars=covariance,
                        rasterize_mode=self.config.rasterize_mode,
                    )
                    background = torch.tensor(
                        self.config.background_rgb,
                        device=rgb.device,
                        dtype=rgb.dtype,
                    ).view(1, 1, 1, 3)
                    rgb = rgb + (1.0 - alpha) * background
                    if self.config.clamp_output:
                        rgb = rgb.clamp(0.0, 1.0)
                        alpha = alpha.clamp(0.0, 1.0)
                    rgba = torch.cat([rgb, alpha], dim=-1).permute(0, 3, 1, 2)
                    batch_frames.append(rgba)
                outputs.append(torch.stack(batch_frames))
        return torch.stack(outputs)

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
        group_count = batch_size * time_steps
        tile_offsets = (
            torch.arange(group_count, device=xyz.device, dtype=torch.float32)
            .reshape(batch_size, time_steps)
            * 100.0
        )
        with torch.autocast(device_type="cuda", enabled=False):
            means = xyz.float().clone()
            means[..., 0] += tile_offsets[:, :, None]
            covariance = covariance_all.float().reshape(-1, 3, 3)
            feature = deformed["feature"].float()
            feature = feature[:, None].expand(-1, time_steps, -1, -1, -1)
            feature = feature.reshape(-1, feature.shape[-2], 3)
            opacity = deformed["opacity"].float()
            if opacity.min() < 0.0 or opacity.max() > 1.0:
                opacity = opacity.sigmoid()
            if "valid_mask" in deformed:
                opacity = opacity.masked_fill(~deformed["valid_mask"][..., None], 0.0)
            opacity = opacity[:, None].expand(-1, time_steps, -1, -1).reshape(-1)
            sh_degree = int(round(math.sqrt(feature.shape[-2]) - 1))
            c2ws = dynamic["c2ws"].float().clone()
            c2ws[..., 0, 3] += tile_offsets[:, :, None]
            intr = dynamic["intr"].float().reshape(-1, 4)
            intr_matrix = torch.zeros(
                group_count * target_views,
                3,
                3,
                device=xyz.device,
                dtype=torch.float32,
            )
            intr_matrix[:, 0, 0] = intr[:, 0]
            intr_matrix[:, 1, 1] = intr[:, 1]
            intr_matrix[:, 0, 2] = intr[:, 2]
            intr_matrix[:, 1, 2] = intr[:, 3]
            intr_matrix[:, 2, 2] = 1.0
            rgb, alpha, _ = rasterization(
                means=means.reshape(-1, 3),
                quats=None,
                scales=None,
                opacities=opacity,
                colors=feature,
                viewmats=torch.linalg.inv(c2ws.reshape(-1, 4, 4)),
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
            rgba = torch.cat([rgb, alpha], dim=-1)
            return rgba.reshape(
                batch_size, time_steps, target_views, height, width, 4
            ).permute(0, 1, 2, 5, 3, 4)

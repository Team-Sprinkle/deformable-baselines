"""Independent loss components composed by UnifiedTrainingLoss."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

def _zero(backend_output: Mapping[str, Any], mpm_output: Mapping[str, Any] | None) -> torch.Tensor:
    if "gaussians" in backend_output:
        return backend_output["gaussians"]["xyz"].sum() * 0.0
    return mpm_output["object_points_m"].sum() * 0.0


def _trajectory_inputs(
    mpm_output: Mapping[str, Any] | None,
    batch: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if mpm_output is None:
        raise RuntimeError("Trajectory loss requires MPM output")
    predicted = mpm_output.get("object_points_m")
    target = mpm_output.get(
        "target_object_points_m",
        batch.get("rollout", {}).get("object_points_m"),
    )
    if not isinstance(predicted, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise KeyError("Trajectory loss requires predicted and target point tensors")
    if predicted.shape[0] != target.shape[0] or predicted.shape[-1] != 3:
        raise ValueError(f"Trajectory shape mismatch: {predicted.shape} vs {target.shape}")
    if predicted.shape[1] > target.shape[1]:
        raise ValueError("Predicted trajectory is longer than target")
    time_steps = predicted.shape[1]
    target = target[:, :time_steps]
    visibility = mpm_output.get(
        "target_visibility", batch["rollout"]["point_visibility"]
    )[:, :time_steps].bool()
    motion_valid = mpm_output.get(
        "target_motion_valid", batch["rollout"]["motion_valid"]
    )[:, :time_steps].bool()
    return predicted, target, visibility, motion_valid


@dataclass(frozen=True)
class TrackedTrajectoryLossConfig:
    norm_order: float = 2.0
    normalize_by_target_motion: bool = False
    motion_scale_floor_m: float = 1e-4


class TrackedTrajectoryLoss(nn.Module):
    """Mean metric displacement over visible, motion-valid correspondences."""

    def __init__(self, config: TrackedTrajectoryLossConfig | None = None):
        super().__init__()
        self.config = config or TrackedTrajectoryLossConfig()

    def forward(self, backend_output, mpm_output, batch):
        zero = _zero(backend_output, mpm_output)
        has_trajectory = torch.as_tensor(
            batch.get("supervision", {}).get("has_trajectory", False),
            device=zero.device,
        ).any()
        if not has_trajectory:
            return {"trajectory_loss": zero}
        predicted, target, visibility, motion_valid = _trajectory_inputs(
            mpm_output, batch
        )
        tracked = mpm_output.get("tracked_object_points_m", predicted)
        target = mpm_output.get("tracked_target_object_points_m", target)
        visibility = mpm_output.get("tracked_target_visibility", visibility).bool()
        motion_valid = mpm_output.get(
            "tracked_target_motion_valid", motion_valid
        ).bool()
        if tracked.shape != target.shape:
            raise ValueError("Tracked trajectory requires one-to-one point correspondence")
        valid = visibility & motion_valid
        displacement = torch.linalg.vector_norm(
            tracked - target, ord=self.config.norm_order, dim=-1
        )
        # Each object by itself, so that a batch gives the mean of what its objects give alone.
        amount = valid.sum((1, 2))
        each = (displacement * valid).sum((1, 2)) / amount.clamp_min(1)
        if self.config.normalize_by_target_motion:
            target_motion = torch.linalg.vector_norm(
                target - target[:, :1], ord=self.config.norm_order, dim=-1
            )
            each = each / (target_motion * valid).amax((1, 2)).clamp_min(self.config.motion_scale_floor_m)
        loss = each[amount > 0].mean() if valid.any() else zero
        if isinstance(mpm_output, dict):
            mpm_output["trajectory_loss_by_sample"] = each.detach()
        return {"trajectory_loss": loss}


def _nearest_distance(points, cloud, cloud_mask, pairs: int = 100_000_000):
    """Distance to the nearest valid cloud point, keeping only the chosen pairs for autograd.

    ``pairs`` is how many distances are held at once, 4 bytes each.
    """
    chunk = max(1, min(1024, pairs // (cloud.shape[0] * cloud.shape[1])))
    with torch.no_grad():
        nearest = torch.cat([
            torch.cdist(part.float(), cloud.float()).masked_fill(~cloud_mask[:, None], torch.inf).argmin(dim=2)
            for part in points.split(chunk, dim=1)
        ], dim=1)
    chosen = cloud.gather(1, nearest[..., None].expand(-1, -1, 3))
    return torch.linalg.vector_norm(points - chosen, dim=-1)


@dataclass(frozen=True)
class ChamferTrajectoryLossConfig:
    predicted_to_target_weight: float = 1.0
    target_to_predicted_weight: float = 1.0
    normalize_by_object_scale: bool = False
    object_scale_floor_m: float = 1e-3


class ChamferTrajectoryLoss(nn.Module):
    """Symmetric Chamfer loss for Gaussian particles without correspondence."""

    def __init__(self, config: ChamferTrajectoryLossConfig | None = None):
        super().__init__()
        self.config = config or ChamferTrajectoryLossConfig()

    def forward(self, backend_output, mpm_output, batch):
        zero = _zero(backend_output, mpm_output)
        has_trajectory = torch.as_tensor(
            batch.get("supervision", {}).get("has_trajectory", False),
            device=zero.device,
        ).any()
        if not has_trajectory:
            return {"chamfer_loss": zero}
        predicted, target, visibility, _ = _trajectory_inputs(mpm_output, batch)
        batch_frames = predicted.shape[0] * predicted.shape[1]
        first = predicted.reshape(batch_frames, predicted.shape[2], 3)
        second = target.reshape(batch_frames, target.shape[2], 3)
        target_mask = visibility.reshape(batch_frames, visibility.shape[2])
        point_mask = mpm_output.get("object_point_mask")
        predicted_mask = (
            torch.ones(first.shape[:2], dtype=torch.bool, device=first.device) if point_mask is None
            else point_mask[:, None].expand(-1, predicted.shape[1], -1).flatten(0, 1).bool()
        )
        predicted_to_target = _nearest_distance(first, second, target_mask)
        predicted_to_target = (
            predicted_to_target.masked_fill(~predicted_mask, 0.0).sum(dim=1)
            / predicted_mask.sum(dim=1).clamp_min(1)
        )
        target_to_predicted = _nearest_distance(second, first, predicted_mask)
        target_to_predicted = (
            (target_to_predicted * target_mask).sum(dim=1)
            / target_mask.sum(dim=1).clamp_min(1)
        )
        valid_frames = target_mask.any(dim=1)
        frame_losses = (
            self.config.predicted_to_target_weight * predicted_to_target
            + self.config.target_to_predicted_weight * target_to_predicted
        )
        frames = valid_frames.view(predicted.shape[:2])
        each = (frame_losses.view(predicted.shape[:2]) * frames).sum(1) / frames.sum(1).clamp_min(1)
        if self.config.normalize_by_object_scale:
            initial = target[:, 0]
            object_scale = (initial.amax(dim=1) - initial.amin(dim=1)).amax(dim=1)
            each = each / object_scale.clamp_min(self.config.object_scale_floor_m)
        loss = each[frames.any(1)].mean() if valid_frames.any() else zero
        return {"chamfer_loss": loss}


@dataclass(frozen=True)
class DynamicRenderingLossConfig:
    background_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    use_object_mask: bool = True
    mask_epsilon: float = 1e-6


class DynamicRenderingLoss(nn.Module):
    """RGB and opacity losses between post-MPM renders and dynamic targets."""

    def __init__(self, config: DynamicRenderingLossConfig | None = None):
        super().__init__()
        self.config = config or DynamicRenderingLossConfig()

    def forward(self, backend_output, mpm_output, batch):
        zero = _zero(backend_output, mpm_output)
        target = batch.get("dynamic", {}).get("images")
        if not isinstance(target, torch.Tensor):
            return {
                "dynamic_rendering_loss": zero,
                "dynamic_opacity_loss": zero,
            }
        if mpm_output is None or not isinstance(
            mpm_output.get("renderings"), torch.Tensor
        ):
            raise RuntimeError("Dynamic rendering loss requires rendered MPM output")
        rendered = mpm_output["renderings"]
        target = target.to(rendered.device)
        if rendered.shape != target.shape:
            raise ValueError(
                f"Dynamic rendering shape mismatch: {rendered.shape} vs {target.shape}"
            )
        target_rgb = target[..., :3, :, :]
        provided_mask = batch.get("dynamic", {}).get("masks")
        if self.config.use_object_mask and isinstance(provided_mask, torch.Tensor):
            target_alpha = provided_mask.to(rendered.device, rendered.dtype)
        else:
            target_alpha = target[..., 3:4, :, :]
        background = torch.tensor(
            self.config.background_rgb,
            device=target.device,
            dtype=target.dtype,
        ).view(1, 1, 1, 3, 1, 1)
        target_rgb = target_rgb * target_alpha + (1.0 - target_alpha) * background
        pred_rgb = rendered[..., :3, :, :]
        pred_alpha = rendered[..., 3:4, :, :]
        rgb_error = (pred_rgb - target_rgb).square()
        if self.config.use_object_mask and isinstance(provided_mask, torch.Tensor):
            denominator = target_alpha.flatten(1).sum(1) * pred_rgb.shape[-3]
            rgb_loss = ((rgb_error * target_alpha).flatten(1).sum(1) / denominator.clamp_min(
                self.config.mask_epsilon
            )).mean()
            opacity_loss = (pred_alpha - target_alpha).square().mean()
        else:
            rgb_loss = rgb_error.mean()
            # RGB-only sources have synthetic alpha=1; do not supervise opacity.
            opacity_loss = zero
        return {
            "dynamic_rendering_loss": rgb_loss,
            "dynamic_opacity_loss": opacity_loss,
        }


class _MeanInPieces(torch.autograd.Function):
    """Mean of ``metric(images, targets)``, a few images at a time.

    Each piece goes back through the metric at once and forgets what it kept for that. Only the gradient of the
    images stays, so the memory does not grow with the length of a clip.
    """

    @staticmethod
    def forward(ctx, images, targets, metric, piece):
        total, slopes = images.new_zeros((), dtype=torch.float32), []
        for part, target in zip(images.split(piece), targets.split(piece)):
            with torch.set_grad_enabled(ctx.needs_input_grad[0]):
                part = part.detach().requires_grad_(ctx.needs_input_grad[0])
                value = metric(part, target).float().mean() * (len(part) / len(images))
                if ctx.needs_input_grad[0]:
                    slopes.append(torch.autograd.grad(value, part)[0])
            total += value.detach()
        if slopes:
            ctx.save_for_backward(torch.cat(slopes))
        return total

    @staticmethod
    def backward(ctx, gradient):
        return ctx.saved_tensors[0] * gradient, None, None, None


@dataclass(frozen=True)
class DynamicLPIPSLossConfig:
    enabled: bool = False
    net: str = "vgg"
    background_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    max_resolution: int | None = None
    images_at_once: int = 16  # changes the memory, not the result
    cameras: int = 4  # how many of the views it compares, evenly spread; all of them when there are fewer
    dropout: bool = False  # drop features of the metric at random while training, which makes the loss random


class DynamicLPIPSLoss(nn.Module):
    """LPIPS on masked, post-MPM RGB sequences."""

    def __init__(self, config: DynamicLPIPSLossConfig | None = None):
        super().__init__()
        self.config = config or DynamicLPIPSLossConfig()
        self.metric = None
        if self.config.cameras < 1 or self.config.images_at_once < 1:
            raise ValueError("LPIPS needs at least one camera and one image at once")
        if self.config.enabled:
            try:
                from kiui.lpips import LPIPS
            except ImportError as exc:
                raise ImportError("Dynamic LPIPS requires kiui") from exc
            self.metric = LPIPS(net=self.config.net).eval()
            self.metric.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.metric is not None:
            self.metric.train(mode and self.config.dropout)
        return self

    def _chosen_views(self, count: int) -> list[int]:
        used = min(self.config.cameras, count)
        return [index * count // used for index in range(used)]

    def forward(self, backend_output, mpm_output, batch):
        zero = _zero(backend_output, mpm_output)
        target = batch.get("dynamic", {}).get("images")
        if not self.config.enabled or not isinstance(target, torch.Tensor):
            return {"dynamic_lpips_loss": zero}
        if mpm_output is None or not isinstance(
            mpm_output.get("renderings"), torch.Tensor
        ):
            raise RuntimeError("Dynamic LPIPS requires rendered MPM output")
        rendered = mpm_output["renderings"]  # (B, T, V, C, H, W)
        views = self._chosen_views(rendered.shape[2])
        rendered, target = rendered[:, :, views], target[:, :, views].to(rendered.device)
        mask = batch.get("dynamic", {}).get("masks")
        if isinstance(mask, torch.Tensor):
            mask = mask[:, :, views].to(rendered.device, rendered.dtype)
            background = torch.tensor(
                self.config.background_rgb,
                device=rendered.device,
                dtype=rendered.dtype,
            ).view(1, 1, 1, 3, 1, 1)
            predicted_rgb = rendered[..., :3, :, :] * mask + background * (1 - mask)
            target_rgb = target[..., :3, :, :] * mask + background * (1 - mask)
        else:
            predicted_rgb = rendered[..., :3, :, :]
            target_rgb = target[..., :3, :, :]
        predicted_rgb = predicted_rgb.flatten(0, 2) * 2.0 - 1.0
        target_rgb = target_rgb.flatten(0, 2) * 2.0 - 1.0
        if (
            self.config.max_resolution is not None
            and max(predicted_rgb.shape[-2:]) > self.config.max_resolution
        ):
            size = (self.config.max_resolution, self.config.max_resolution)
            predicted_rgb = F.interpolate(
                predicted_rgb, size=size, mode="bilinear", align_corners=False
            )
            target_rgb = F.interpolate(
                target_rgb, size=size, mode="bilinear", align_corners=False
            )
        return {
            "dynamic_lpips_loss": _MeanInPieces.apply(predicted_rgb, target_rgb, self.metric, self.config.images_at_once)
        }


@dataclass(frozen=True)
class MaterialRegularityLossConfig:
    E_mpa: float = 0.2  # the usual values, from which a material has to be drawn away by what it was seen to do
    nu: float = 0.3
    nu_unit: float = 0.1  # a change of nu that weighs like one of E by a factor e, and like a decade of E in the size
    reach_m: float = 0.02  # points nearer than this are neighbours
    per_m: float = 0.04  # the difference is counted over this distance
    neighbours: int = 16
    softness: float = 0.01  # rounds off the absolute value at zero
    seed: int = 0

    def __post_init__(self):
        if min(self.E_mpa, self.nu_unit, self.reach_m, self.per_m, self.neighbours, self.softness) <= 0:
            raise ValueError("Every scale of the material loss must be positive")


class MaterialRegularityLoss(nn.Module):
    """What it costs a predicted material to vary within an object and to be unusual.

    ``material_neighbour_loss`` is the mean of |d ln E| + |d nu| / ``nu_unit``, and the same as E for density and yield stress, between near points, over ``per_m``. The
    absolute value asks no more for one clear border than for a slow change of the same size.
    ``material_size_loss`` is the mean square of the decades of E and the units of nu away from the usual values.
    Both are zero for what is not predicted point by point. All objects weigh the same.
    """

    def __init__(self, config: MaterialRegularityLossConfig | None = None):
        super().__init__()
        self.config = config or MaterialRegularityLossConfig()

    def _pairs(self, points, mask):
        """Neighbours (N, K) of the points (N, 3) of one object, drawn alike every time, and which are real."""
        generator = torch.Generator(device=points.device).manual_seed(self.config.seed)
        count = min(self.config.neighbours, len(points))
        found, real = [], []
        for start in range(0, len(points), 1024):
            part = points[start:start + 1024]
            near = (torch.cdist(part, points) < self.config.reach_m) & mask & mask[start:start + 1024, None]
            near[torch.arange(len(part)), torch.arange(start, start + len(part))] = False
            draw = torch.rand(near.shape, generator=generator, device=points.device).masked_fill(~near, -1.0).topk(count, dim=1)
            found.append(draw.indices)
            real.append(draw.values >= 0)
        return torch.cat(found), torch.cat(real)

    def forward(self, backend_output, mpm_output, batch):
        config, zero = self.config, _zero(backend_output, mpm_output)
        output = mpm_output or {}
        # In units in which a difference of one counts the same for both.
        # The usual values are those of the dataset, where it gives any.
        fields = [
            (output[f"material_log_{name}"], 1.0, output.get(f"usual_log_{name}", math.log(config.E_mpa * 1e6)), math.log(10.0))
            for name in ("E", "density", "yield") if f"material_log_{name}" in output]
        if "material_nu" in output:
            fields.append((output["material_nu"], config.nu_unit, output.get("usual_nu", config.nu), config.nu_unit))
        if not fields:
            return {"material_neighbour_loss": zero, "material_size_loss": zero}
        points, mask = output["material_points_m"], output["material_point_mask"]
        with torch.autocast(device_type=points.device.type, enabled=False):
            apart, unusual = [], []
            for index in range(len(points)):
                with torch.no_grad():
                    other, real = self._pairs(points[index], mask[index])
                    distance = torch.linalg.vector_norm(points[index][:, None] - points[index][other], dim=-1).clamp_min(1e-3)
                for value, unit, usual, wide in fields:
                    usual = usual[index] if isinstance(usual, torch.Tensor) else usual
                    value = value[index].float()
                    change = (value[:, None] - value[other]) / unit
                    change = (change.square() + config.softness**2).sqrt() - config.softness
                    apart.append((change * config.per_m / distance * real).sum() / real.sum().clamp_min(1))
                    unusual.append((((value - usual) / wide).square() * mask[index]).sum() / mask[index].sum().clamp_min(1))
            return {
                "material_neighbour_loss": torch.stack(apart).sum() / len(points),
                "material_size_loss": torch.stack(unusual).sum() / len(points),
            }


@dataclass(frozen=True)
class PhysicsLabelLossConfig:
    variance_floor: float = 1e-2
    nll_max: float = 100.0


class PhysicsLabelLoss(nn.Module):
    """Material classification and probabilistic E/nu label supervision."""

    def __init__(self, config: PhysicsLabelLossConfig | None = None):
        super().__init__()
        self.config = config or PhysicsLabelLossConfig()

    def forward(self, backend_output, mpm_output, batch):
        zero = _zero(backend_output, mpm_output)
        mask = torch.as_tensor(
            batch.get("supervision", {}).get("has_physics_label", False),
            dtype=torch.bool,
            device=zero.device,
        ).reshape(-1)
        if not mask.any():
            return {"material_loss": zero, "E_loss": zero, "nu_loss": zero}
        logits = backend_output["phys_logits"]
        target_class = batch["physical_class"].long().to(zero.device)
        one_hot = F.one_hot(target_class, num_classes=logits.shape[-1]).to(
            logits.dtype
        )
        material = F.binary_cross_entropy_with_logits(
            logits, one_hot, reduction="none"
        ).mean(dim=-1)[mask].mean()
        e_target = batch["E"]
        nu_target = batch["nu"]
        return {
            "material_loss": material,
            "E_loss": self._regression(
                backend_output["E_mu"], backend_output["E_var"], e_target, mask
            ),
            "nu_loss": self._regression(
                backend_output["nu_mu"],
                backend_output["nu_var"],
                nu_target,
                mask,
            ),
        }

    def _regression(self, mean, variance, target, mask):
        mean = mean.float().reshape(-1)
        variance = variance.float().reshape(-1).clamp_min(
            self.config.variance_floor
        )
        target = target.float().to(mean.device).reshape(-1)
        nll = (
            0.5 * math.log(2.0 * math.pi)
            + 0.5 * torch.log(variance)
            + 0.5 * (target - mean).square() / variance
        ).clamp_max(self.config.nll_max)
        return (nll + (mean - target).square())[mask].mean()

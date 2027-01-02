"""Per-stage runtime validation for every joint-training step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class PipelineValidationConfig:
    enabled: bool = True
    min_gaussians: int = 1
    max_gaussians: int = 2_000_000
    min_E_pa: float = 1e2
    max_E_pa: float = 1e12
    min_nu: float = -0.99
    max_nu: float = 0.4999
    max_abs_position_m: float = 100.0
    min_detF: float = 1e-4
    max_detF: float = 1e4
    min_render_std: float = 1e-8
    min_controller_motion_m: float = 0.0
    min_mpm_motion_m: float = 0.0
    min_render_temporal_delta: float = 0.0
    min_controller_contact_count: int = 0
    max_abs_loss: float = 1e6
    max_gradient_norm: float = 1e4
    tensor_tolerance: float = 1e-4
    require_nonzero_gradient: bool = True
    require_optimizer_update: bool = True


def _finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"{name} contains NaN or Inf")


class PipelineValidator:
    """Validate every module boundary and optimization step."""

    def __init__(self, config: PipelineValidationConfig | None = None):
        self.config = config or PipelineValidationConfig()

    def validate_batch(self, batch: Mapping[str, Any]) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        images = batch["input_images"]
        _finite(images, "batch.input_images")
        tolerance = self.config.tensor_tolerance
        if images.min() < -tolerance or images.max() > 1.0 + tolerance:
            raise RuntimeError("Input images are outside [0,1]")
        metrics = {
            "input_min": float(images.min()),
            "input_max": float(images.max()),
        }
        rollout = batch.get("rollout", {})
        points = rollout.get("object_points_m")
        if isinstance(points, torch.Tensor):
            _finite(points, "batch.rollout.object_points_m")
            if points.abs().max() > self.config.max_abs_position_m:
                raise RuntimeError("Observed trajectory exceeds metric bounds")
            metrics["target_points"] = float(points.shape[-2])
            metrics["target_frames"] = float(points.shape[-3])
        controllers = rollout.get("controller_points_m")
        if isinstance(controllers, torch.Tensor) and controllers.shape[1] > 1:
            _finite(controllers, "batch.rollout.controller_points_m")
            controller_motion = torch.linalg.vector_norm(
                controllers[:, 1:] - controllers[:, :-1], dim=-1
            )
            metrics["controller_motion_max_m"] = float(
                controller_motion.detach().max()
            )
            if controller_motion.max() < self.config.min_controller_motion_m:
                raise RuntimeError("Controller trajectory is static")
        dynamic = batch.get("dynamic", {}).get("images")
        if isinstance(dynamic, torch.Tensor):
            _finite(dynamic, "batch.dynamic.images")
            metrics["dynamic_frames"] = float(dynamic.shape[1])
        return metrics

    def validate_perception(self, output: Mapping[str, Any]) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        xyz = output["gaussians"]["xyz"]
        _finite(xyz, "perception.gaussians.xyz")
        count = xyz.shape[1]
        if count < self.config.min_gaussians or count > self.config.max_gaussians:
            raise RuntimeError(f"Unreasonable Gaussian count: {count}")
        for key in ("E_mu", "E_var", "nu_mu", "nu_var", "phys_logits"):
            _finite(output[key], f"perception.{key}")
        if (output["E_var"] <= 0).any() or (output["nu_var"] <= 0).any():
            raise RuntimeError("Physics predictive variance must be positive")
        return {
            "gaussian_count": float(count),
            "gaussian_abs_max": float(xyz.detach().abs().max()),
        }

    def attach_perception_gradient_hooks(self, output: Mapping[str, Any]) -> None:
        if not self.config.enabled:
            return
        tensors = {
            f"gaussians.{name}": tensor
            for name, tensor in output.get("gaussians", {}).items()
            if isinstance(tensor, torch.Tensor)
        }
        tensors.update(
            {
                name: output.get(name)
                for name in ("E_mu", "E_var", "nu_mu", "nu_var", "phys_logits")
            }
        )
        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.requires_grad:
                continue

            def check(gradient, tensor_name=name):
                _finite(gradient, f"perception_output_gradient.{tensor_name}")
                return gradient

            tensor.register_hook(check)

    def validate_mpm(self, output: Mapping[str, Any]) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        points = output["object_points_m"]
        _finite(points, "mpm.object_points_m")
        if points.abs().max() > self.config.max_abs_position_m:
            raise RuntimeError("MPM trajectory exceeds metric bounds")
        e_pa = output["E_pa"]
        nu = output["nu"]
        _finite(e_pa, "mpm.E_pa")
        _finite(nu, "mpm.nu")
        if e_pa.min() < self.config.min_E_pa or e_pa.max() > self.config.max_E_pa:
            raise RuntimeError("MPM E is outside configured physical bounds")
        if nu.min() < self.config.min_nu or nu.max() > self.config.max_nu:
            raise RuntimeError("MPM nu is outside configured physical bounds")
        metrics = {
            "mpm_frames": float(points.shape[1]),
            "mpm_particles": float(points.shape[2]),
            "E_pa": float(e_pa.detach().mean()),
            "nu": float(nu.detach().mean()),
        }
        point_mask = output.get("object_point_mask")
        if point_mask is not None:
            metrics["mpm_particles"] = float(point_mask.sum(dim=-1).float().mean())
        for key in (
            "controller_particle_min_distance_m",
            "controller_initial_contact_count",
            "substeps_per_frame",
            "effective_sim_dt",
            "mpm_domain_size_m",
            "particle_volume_m3",
            "particle_volume_sim",
            "bulk_modulus_pa",
            "shear_modulus_pa",
            "E_low_pa",
            "E_high_pa",
            "nu_low",
            "nu_high",
            "density_low_kg_m3",
            "density_high_kg_m3",
            "yield_low_pa",
            "yield_high_pa",
        ):
            value = output.get(key)
            if isinstance(value, torch.Tensor):
                _finite(value, f"mpm.{key}")
                metrics[key] = float(value.detach().float().mean())
        contact_count = output.get("controller_initial_contact_count")
        if (
            isinstance(contact_count, torch.Tensor)
            and contact_count < self.config.min_controller_contact_count
        ):
            raise RuntimeError("MPM controller has no initial particle contact")
        if points.shape[1] > 1:
            displacement = torch.linalg.vector_norm(
                points[:, 1:] - points[:, :1], dim=-1
            )
            if point_mask is not None:
                displacement = displacement.transpose(1, 2)[point_mask]
            metrics["trajectory_motion_mean_m"] = float(
                displacement.detach().mean()
            )
            metrics["trajectory_motion_max_m"] = float(
                displacement.detach().max()
            )
            if displacement.max() < self.config.min_mpm_motion_m:
                raise RuntimeError("MPM trajectory is static")
        deformation = output.get("deformation_gradients_model")
        if isinstance(deformation, torch.Tensor):
            _finite(deformation, "mpm.deformation_gradients_model")
            determinant = torch.linalg.det(deformation.float())
            _finite(determinant, "mpm.detF")
            if determinant.min() < self.config.min_detF:
                raise RuntimeError("MPM deformation gradient has non-positive volume")
            if determinant.max() > self.config.max_detF:
                raise RuntimeError("MPM deformation gradient volume exploded")
            metrics["detF_min"] = float(determinant.detach().min())
            metrics["detF_max"] = float(determinant.detach().max())
            identity = torch.eye(3, device=deformation.device)
            metrics["F_change_max"] = float(
                (deformation.detach() - identity).abs().max()
            )
        deformed = output.get("deformed_gaussians")
        if isinstance(deformed, Mapping):
            covariance = deformed["covariance"]
            _finite(covariance, "mpm.deformed_gaussians.covariance")
            eigenvalues = torch.linalg.eigvalsh(covariance.float())
            if eigenvalues.min() < -self.config.tensor_tolerance:
                raise RuntimeError("Deformed Gaussian covariance is not PSD")
            metrics["cov_eigen_min"] = float(eigenvalues.detach().min())
            metrics["cov_eigen_max"] = float(eigenvalues.detach().max())
        return metrics

    def attach_mpm_gradient_hooks(self, output: Mapping[str, Any]) -> None:
        if not self.config.enabled:
            return
        deformed = output.get("deformed_gaussians")
        if not isinstance(deformed, Mapping):
            return
        for name in ("xyz", "covariance", "feature", "opacity"):
            tensor = deformed.get(name)
            if not isinstance(tensor, torch.Tensor) or not tensor.requires_grad:
                continue

            def check(gradient, tensor_name=name):
                _finite(gradient, f"renderer_input_gradient.{tensor_name}")
                return gradient

            tensor.register_hook(check)

    def validate_rendering(self, rendered: torch.Tensor) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        _finite(rendered, "renderer.rgba")
        tolerance = self.config.tensor_tolerance
        if rendered.min() < -tolerance or rendered.max() > 1.0 + tolerance:
            raise RuntimeError(
                "Rendered RGBA is outside [0,1]: "
                f"min={float(rendered.detach().min())}, "
                f"max={float(rendered.detach().max())}"
            )
        render_std = rendered.detach().float().std()
        if render_std < self.config.min_render_std:
            raise RuntimeError("Dynamic rendering is constant")
        metrics = {
            "render_min": float(rendered.detach().min()),
            "render_max": float(rendered.detach().max()),
            "render_std": float(render_std),
        }
        if rendered.shape[1] > 1:
            temporal_delta = (rendered[:, 1:] - rendered[:, :-1]).detach().abs().mean()
            metrics["render_temporal_delta"] = float(temporal_delta)
            if temporal_delta < self.config.min_render_temporal_delta:
                raise RuntimeError("Dynamic rendering has no temporal change")
        return metrics

    def validate_loss(self, losses: Mapping[str, torch.Tensor]) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        metrics = {}
        for name, value in losses.items():
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                raise RuntimeError(f"Loss {name} must be a scalar tensor")
            _finite(value, f"loss.{name}")
            scalar = float(value.detach())
            if scalar < -self.config.tensor_tolerance:
                raise RuntimeError(f"Loss {name} is negative: {scalar}")
            if abs(scalar) > self.config.max_abs_loss:
                raise RuntimeError(f"Loss {name} is unreasonably large: {scalar}")
            metrics[name] = scalar
        return metrics

    def validate_gradients(self, model: torch.nn.Module) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        gradients = []
        by_module: dict[str, list[torch.Tensor]] = {}
        by_head: dict[str, list[torch.Tensor]] = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            _finite(parameter.grad, f"gradient.{name}")
            norm = parameter.grad.detach().float().norm()
            gradients.append(norm)
            module = name.split(".", 1)[0]
            by_module.setdefault(module, []).append(norm)
            if ".dpt_head." in name:
                by_head.setdefault("gaussian_head", []).append(norm)
            elif any(
                token in name
                for token in (
                    ".phys_token_decoder.",
                    ".E_token_decoder.",
                    ".nu_token_decoder.",
                )
            ):
                by_head.setdefault("physics_head", []).append(norm)
        if not gradients:
            raise RuntimeError("No trainable gradients were produced")
        norm = torch.stack(gradients).norm()
        if self.config.require_nonzero_gradient and norm <= 0:
            raise RuntimeError("Total gradient norm is zero")
        if norm > self.config.max_gradient_norm:
            raise RuntimeError(
                f"Pre-clip gradient norm is unreasonably large: {float(norm)}"
            )
        metrics = {"validated_grad_norm": float(norm)}
        for module, module_norms in by_module.items():
            metrics[f"gradient_norm/{module}"] = float(
                torch.stack(module_norms).norm()
            )
        for head, head_norms in by_head.items():
            metrics[f"gradient_norm/{head}"] = float(torch.stack(head_norms).norm())
        return metrics

    def validate_optimizer_update(
        self, before: torch.Tensor, after: torch.Tensor
    ) -> dict[str, float]:
        if not self.config.enabled:
            return {}
        _finite(after, "optimizer.parameter_after")
        change = torch.linalg.vector_norm((after - before).float())
        if self.config.require_optimizer_update and change <= 0:
            raise RuntimeError("Optimizer did not update the sampled parameter")
        return {"parameter_update_norm": float(change.detach())}

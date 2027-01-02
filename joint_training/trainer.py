"""Minimal optimizer-owning trainer for supervised and future RL objectives."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from omegaconf import OmegaConf

from .data import move_batch_to_device


@dataclass(frozen=True)
class UnifiedTrainerConfig:
    device: str = "cuda:0"
    max_steps: int = 1
    grad_clip_norm: float = 5.0
    material_grad_clip_norm: float = 1.0
    e_grad_clip_norm: float = 1.0
    nu_grad_clip_norm: float = 1.0
    density_grad_clip_norm: float = 1.0
    yield_grad_clip_norm: float = 1.0
    gaussian_grad_clip_norm: float = 5.0
    normalize_material_gradients: bool = True
    gradient_ema_decay: float = 0.95
    gradient_normalization_target: float = 1.0
    gradient_normalization_epsilon: float = 1e-12
    gradient_normalization_max_scale: float = 100.0
    use_amp: bool = True
    amp_dtype: str = "bf16"
    output_dir: str = "outputs/joint_training"
    checkpoint_every: int = 100
    material_parameter_tokens: tuple[str, ...] = (".phys_token_decoder.",)
    e_parameter_tokens: tuple[str, ...] = (".E_token_decoder.",)
    nu_parameter_tokens: tuple[str, ...] = (".nu_token_decoder.",)
    density_parameter_tokens: tuple[str, ...] = (".material_head.density_point_head.",)
    yield_parameter_tokens: tuple[str, ...] = (".material_head.yield_point_head.",)
    gaussian_parameter_tokens: tuple[str, ...] = (".dpt_head.",)
    deterministic: bool = False
    deterministic_warn_only: bool = True
    overfit_target_loss: float | None = None
    expected_overfit_samples: int | None = None
    require_overfit_target: bool = False


class UnifiedTrainer:
    """Train any UnifiedModelWrapper with an injected loader and optimizer."""

    def __init__(
        self,
        model: torch.nn.Module,
        dataloader,
        optimizer: torch.optim.Optimizer,
        config: UnifiedTrainerConfig,
    ):
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.config = config
        self.device = torch.device(config.device)
        self._gradient_squared_ema: dict[str, torch.Tensor] = {}
        if not 0.0 <= config.gradient_ema_decay < 1.0:
            raise ValueError("gradient_ema_decay must be in [0,1)")
        if config.gradient_normalization_target <= 0:
            raise ValueError("gradient_normalization_target must be positive")
        if config.gradient_normalization_max_scale <= 0:
            raise ValueError("gradient_normalization_max_scale must be positive")
        self.model.to(self.device)
        if config.deterministic:
            torch.use_deterministic_algorithms(
                True, warn_only=config.deterministic_warn_only
            )
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True

    def fit(self, resolved_config: Any | None = None) -> list[dict[str, float]]:
        self.model.train()
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        iterator = iter(self.dataloader)
        epoch = 0
        metrics = []
        sample_last_losses: dict[str, float] = {}
        amp_dtype = torch.bfloat16 if self.config.amp_dtype == "bf16" else torch.float16
        for step in range(1, self.config.max_steps + 1):
            step_start = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                if hasattr(self.dataloader, "set_epoch"):
                    self.dataloader.set_epoch(epoch)
                iterator = iter(self.dataloader)
                batch = next(iterator)
            batch = move_batch_to_device(batch, self.device)
            if not isinstance(batch, Mapping):
                raise TypeError("Training batch must be a collated mapping")
            logical_batch_size = int(batch["input_images"].shape[0])
            sample_ids = list(map(str, batch.get("sample_id", [])))
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=amp_dtype,
                enabled=self.config.use_amp and self.device.type == "cuda",
            ):
                try:
                    output = self.model(batch)
                except RuntimeError as exc:
                    raise RuntimeError(f"{exc}; sample_ids={sample_ids}") from exc
                loss = output["loss"]["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            if loss.is_cuda:
                torch.cuda.empty_cache()
            loss.backward()
            loss_averages = {
                name: float(value.detach())
                for name, value in output["loss"].items()
                if isinstance(value, torch.Tensor) and value.numel() == 1
            }
            stage_averages = output.get("validation", {})
            step_sample_losses = {
                sample_id: loss_averages["total_loss"] for sample_id in sample_ids
            }
            parameter_groups = self._gradient_parameter_groups()
            raw_grad_norms, normalization_scales, preclip_norms = (
                self._normalize_and_clip_gradients(parameter_groups)
            )
            validator = getattr(self.model, "validator", None)
            try:
                validation_metrics = (
                    validator.validate_gradients(self.model)
                    if validator is not None
                    else {}
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{exc}; sample_ids={list(step_sample_losses)}; "
                    f"stage_validation={stage_averages}"
                ) from exc
            parameters = [
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            grad_norm = torch.stack(
                [parameter.grad.detach().float().norm() for parameter in parameters]
            ).norm()
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient at step {step}")
            if validator is not None:
                sampled_parameter = next(
                    (param for param in parameters if torch.count_nonzero(param.grad) > 0),
                    parameters[0],
                )
                parameter_before = sampled_parameter.detach().clone()
            self.optimizer.step()
            if validator is not None:
                validation_metrics.update(
                    validator.validate_optimizer_update(
                        parameter_before, sampled_parameter.detach()
                    )
                )
            item = {
                "step": float(step),
                "loss": loss_averages["total_loss"],
                "grad_norm": float(grad_norm.detach()),
                "batch_size": float(logical_batch_size),
                "step_time_seconds": time.perf_counter() - step_start,
            }
            if self.device.type == "cuda":
                item["gpu_memory_allocated_bytes"] = float(
                    torch.cuda.memory_allocated(self.device)
                )
                item["gpu_memory_reserved_bytes"] = float(
                    torch.cuda.memory_reserved(self.device)
                )
                item["gpu_peak_memory_bytes"] = float(
                    torch.cuda.max_memory_allocated(self.device)
                )
            for group, norm in preclip_norms.items():
                item[f"preclip_grad_norm/{group}"] = float(norm.detach())
            for group, norm in raw_grad_norms.items():
                item[f"raw_grad_norm/{group}"] = float(norm.detach())
            for group, scale in normalization_scales.items():
                item[f"gradient_normalization_scale/{group}"] = float(scale)
            item.update(loss_averages)
            for stage, stage_metrics in stage_averages.items():
                for name, value in stage_metrics.items():
                    item[f"validation/{stage}/{name}"] = value
            simulation = output.get("mpm")
            if isinstance(simulation, Mapping):
                e_values = simulation.get("E_pa")
                nu_values = simulation.get("nu")
                if isinstance(e_values, torch.Tensor):
                    item["sample_ids"] = sample_ids
                    item["E_pa_by_sample"] = (
                        e_values.detach().float().cpu().tolist()
                    )
                if isinstance(nu_values, torch.Tensor):
                    item["nu_by_sample"] = (
                        nu_values.detach().float().cpu().tolist()
                    )
                by_sample = simulation.get("trajectory_loss_by_sample")
                if isinstance(by_sample, torch.Tensor):
                    item["trajectory_loss_by_sample"] = by_sample.float().cpu().tolist()
                del e_values, nu_values, by_sample
            item.update(validation_metrics)
            metrics.append(item)
            sample_last_losses.update(step_sample_losses)
            print(json.dumps(item, sort_keys=True), flush=True)
            if step % self.config.checkpoint_every == 0:
                self.save_checkpoint(output_dir / f"checkpoint_{step:06d}.pt", step, resolved_config)
            del output, loss, batch, simulation
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self.save_checkpoint(output_dir / "last.pt", self.config.max_steps, resolved_config)
        if self.config.overfit_target_loss is not None:
            summary = {
                "target_loss": self.config.overfit_target_loss,
                "sample_count": len(sample_last_losses),
                "sample_last_losses": sample_last_losses,
                "max_sample_loss": max(sample_last_losses.values(), default=float("inf")),
            }
            summary["target_reached"] = (
                summary["max_sample_loss"] <= self.config.overfit_target_loss
                and (
                    self.config.expected_overfit_samples is None
                    or len(sample_last_losses)
                    == self.config.expected_overfit_samples
                )
            )
            (output_dir / "overfit_metrics.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if self.config.require_overfit_target and not summary["target_reached"]:
                raise RuntimeError(f"Overfit target was not reached: {summary}")
        return metrics

    def _gradient_parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        groups: dict[str, list[torch.nn.Parameter]] = {
            "material": [],
            "youngs_modulus": [],
            "poisson_ratio": [],
            "density": [],
            "yield_stress": [],
            "gaussian": [],
            "other": [],
        }
        token_groups = (
            ("material", self.config.material_parameter_tokens),
            ("youngs_modulus", self.config.e_parameter_tokens),
            ("poisson_ratio", self.config.nu_parameter_tokens),
            ("density", self.config.density_parameter_tokens),
            ("yield_stress", self.config.yield_parameter_tokens),
            ("gaussian", self.config.gaussian_parameter_tokens),
        )
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            matches = [
                group
                for group, tokens in token_groups
                if any(token in name for token in tokens)
            ]
            if len(matches) > 1:
                raise ValueError(f"Gradient parameter groups overlap for {name}")
            groups[matches[0] if matches else "other"].append(parameter)
        return groups

    def _normalize_and_clip_gradients(
        self, groups: Mapping[str, list[torch.nn.Parameter]]
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, float],
        dict[str, torch.Tensor],
    ]:
        raw_norms: dict[str, torch.Tensor] = {}
        normalization_scales: dict[str, float] = {}
        preclip_norms: dict[str, torch.Tensor] = {}
        normalized_groups = {"youngs_modulus", "poisson_ratio", "density", "yield_stress"}
        clip_limits = {
            "material": self.config.material_grad_clip_norm,
            "youngs_modulus": self.config.e_grad_clip_norm,
            "poisson_ratio": self.config.nu_grad_clip_norm,
            "density": self.config.density_grad_clip_norm,
            "yield_stress": self.config.yield_grad_clip_norm,
            "gaussian": self.config.gaussian_grad_clip_norm,
            "other": self.config.grad_clip_norm,
        }
        for group, parameters in groups.items():
            if not parameters:
                continue
            raw_norm = torch.stack(
                [parameter.grad.detach().float().norm() for parameter in parameters]
            ).norm()
            raw_norms[group] = raw_norm
            scale = 1.0
            if (
                self.config.normalize_material_gradients
                and group in normalized_groups
                and torch.isfinite(raw_norm)
                and raw_norm > 0
            ):
                decay = self.config.gradient_ema_decay
                previous = self._gradient_squared_ema.get(group)
                squared = raw_norm.detach().square()
                ema = (
                    squared
                    if previous is None
                    else decay * previous + (1 - decay) * squared
                )
                self._gradient_squared_ema[group] = ema
                denominator = ema.sqrt() + self.config.gradient_normalization_epsilon
                scale = float(
                    (
                        self.config.gradient_normalization_target / denominator
                    ).clamp(max=self.config.gradient_normalization_max_scale)
                )
                with torch.no_grad():
                    for parameter in parameters:
                        parameter.grad.mul_(scale)
            normalization_scales[group] = scale
            preclip_norms[group] = torch.nn.utils.clip_grad_norm_(
                parameters, clip_limits[group]
            )
        return raw_norms, normalization_scales, preclip_norms

    def save_checkpoint(self, path: Path, step: int, resolved_config: Any | None) -> None:
        config = (
            None
            if resolved_config is None
            else OmegaConf.to_container(resolved_config, resolve=True)
        )
        trainable_names = {
            name for name, parameter in self.model.named_parameters() if parameter.requires_grad
        }
        trainable_state = {
            name: value.detach().cpu()
            for name, value in self.model.state_dict().items()
            if name in trainable_names
        }
        torch.save(
            {
                "step": step,
                "model": trainable_state,
                "checkpoint_kind": "trainable_delta",
                "optimizer": self.optimizer.state_dict(),
                "config": config,
            },
            path,
        )

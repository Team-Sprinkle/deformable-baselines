"""Minimal optimizer-owning trainer for supervised and future RL objectives."""

from __future__ import annotations

import json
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
    physics_grad_clip_norm: float = 1.0
    gaussian_grad_clip_norm: float = 5.0
    use_amp: bool = True
    amp_dtype: str = "bf16"
    output_dir: str = "outputs/joint_training"
    checkpoint_every: int = 100
    physics_parameter_tokens: tuple[str, ...] = (
        ".phys_token_decoder.",
        ".E_token_decoder.",
        ".nu_token_decoder.",
    )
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
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                if hasattr(self.dataloader, "set_epoch"):
                    self.dataloader.set_epoch(epoch)
                iterator = iter(self.dataloader)
                batch = next(iterator)
            batch = move_batch_to_device(batch, self.device)
            sampled_parameter = next(
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            )
            parameter_before = sampled_parameter.detach().clone()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=amp_dtype,
                enabled=self.config.use_amp and self.device.type == "cuda",
            ):
                try:
                    output = self.model(batch)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"{exc}; sample_id={batch.get('sample_id')}"
                    ) from exc
                loss = output["loss"]["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            loss.backward()
            parameter_groups = {
                "physics": [],
                "gaussian": [],
                "other": [],
            }
            for name, parameter in self.model.named_parameters():
                if not parameter.requires_grad or parameter.grad is None:
                    continue
                if any(token in name for token in self.config.physics_parameter_tokens):
                    parameter_groups["physics"].append(parameter)
                elif any(
                    token in name for token in self.config.gaussian_parameter_tokens
                ):
                    parameter_groups["gaussian"].append(parameter)
                else:
                    parameter_groups["other"].append(parameter)
            preclip_norms = {}
            clip_limits = {
                "physics": self.config.physics_grad_clip_norm,
                "gaussian": self.config.gaussian_grad_clip_norm,
                "other": self.config.grad_clip_norm,
            }
            for group, group_parameters in parameter_groups.items():
                if group_parameters:
                    preclip_norms[group] = torch.nn.utils.clip_grad_norm_(
                        group_parameters, clip_limits[group]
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
                    f"{exc}; sample_id={batch.get('sample_id')}; "
                    f"stage_validation={output.get('validation')}"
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
            self.optimizer.step()
            if validator is not None:
                validation_metrics.update(
                    validator.validate_optimizer_update(
                        parameter_before, sampled_parameter.detach()
                    )
                )
            item = {
                "step": float(step),
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm.detach()),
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
            for name, value in output["loss"].items():
                if isinstance(value, torch.Tensor) and value.numel() == 1:
                    item[name] = float(value.detach())
            for stage, stage_metrics in output.get("validation", {}).items():
                for name, value in stage_metrics.items():
                    item[f"validation/{stage}/{name}"] = float(value)
            item.update(validation_metrics)
            metrics.append(item)
            sample_ids = batch.get("sample_id", [])
            if isinstance(sample_ids, list) and len(sample_ids) == 1:
                sample_last_losses[str(sample_ids[0])] = float(loss.detach())
            print(json.dumps(item, sort_keys=True), flush=True)
            if step % self.config.checkpoint_every == 0:
                self.save_checkpoint(output_dir / f"checkpoint_{step:06d}.pt", step, resolved_config)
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

#!/usr/bin/env python3
"""Single-GPU PhysGM fine-tuning entrypoint for constrained GPU nodes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from easydict import EasyDict as edict
import torch
from torch.utils.data import DataLoader
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("/workspace/PhysGM"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-list", type=Path)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument(
        "--train-scope",
        choices=("physics", "heads", "full"),
        default="heads",
    )
    return parser.parse_args()


def set_train_scope(model: torch.nn.Module, scope: str) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad_(scope == "full")

    prefixes = []
    if scope in {"physics", "heads"}:
        prefixes.extend(("phys_token_decoder", "E_token_decoder", "nu_token_decoder"))
    if scope == "heads":
        prefixes.append("dpt_head")

    if prefixes:
        for name, parameter in model.named_parameters():
            if name.startswith(tuple(prefixes)):
                parameter.requires_grad_(True)

    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def to_plain(value):
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    return value


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.source_root))

    from data.dataset import Dataset
    from model.physgm import PhysGM

    config = edict(yaml.safe_load(args.config.read_text()))
    if args.data_list is not None:
        config.data.data_path = str(args.data_list)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(1111)
    torch.backends.cuda.matmul.allow_tf32 = bool(config.use_tf32)
    torch.backends.cudnn.allow_tf32 = bool(config.use_tf32)

    dataset = Dataset(config)
    if len(dataset) == 0:
        raise RuntimeError("The PhysGM data list is empty")
    loader = DataLoader(
        dataset,
        batch_size=int(config.training.batch_size_per_gpu),
        shuffle=True,
        num_workers=int(config.training.num_workers),
        pin_memory=True,
        drop_last=False,
    )

    model = PhysGM(config, device).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_status = model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    trainable_names = set_train_scope(model, args.train_scope)
    if not trainable_names:
        raise RuntimeError(f"No trainable parameters for scope {args.train_scope}")

    model.train()
    model.dinov3_extractor.model.eval()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config.training.lr),
        betas=(float(config.training.beta1), float(config.training.beta2)),
        weight_decay=float(config.training.weight_decay),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype = torch.bfloat16 if config.amp_dtype == "bf16" else torch.float16
    iterator = iter(loader)
    started = time.perf_counter()
    metrics = []
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, args.max_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {
            key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda",
            dtype=amp_dtype,
            enabled=bool(config.use_amp),
        ):
            output = model(batch)
            loss = output["loss"]["total_loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            max_norm=float(config.training.grad_clip_norm),
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {step}")
        optimizer.step()

        step_metrics = {
            "step": step,
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm.detach()),
            "gaussian_usage": float(output["gaussian_usage"].mean().detach()),
        }
        metrics.append(step_metrics)
        print(json.dumps(step_metrics), flush=True)

    elapsed = time.perf_counter() - started
    peak_memory_bytes = torch.cuda.max_memory_allocated(device)
    result = {
        "status": "ok",
        "train_scope": args.train_scope,
        "steps": args.max_steps,
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_bytes": peak_memory_bytes,
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "load_missing_keys": list(load_status.missing_keys),
        "load_unexpected_keys": list(load_status.unexpected_keys),
        "metrics": metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    state_dict = model.state_dict()
    if args.train_scope == "full":
        saved_model = state_dict
        checkpoint_kind = "full"
    else:
        trainable_name_set = set(trainable_names)
        saved_model = {
            name: tensor.detach().cpu()
            for name, tensor in state_dict.items()
            if name in trainable_name_set
        }
        checkpoint_kind = "trainable_delta"
    torch.save(
        {
            "model": saved_model,
            "optimizer": optimizer.state_dict(),
            "train_steps_done": args.max_steps,
            "train_scope": args.train_scope,
            "checkpoint_kind": checkpoint_kind,
            "base_checkpoint": str(args.checkpoint),
            "config": to_plain(config),
        },
        args.output_dir / "checkpoint_trainable.pt",
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run actual PhysGM forward/backward through the unified wrapper."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from easydict import EasyDict as edict
from torch.utils.data import Subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--physgm-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--physassets-list", type=Path, required=True)
    parser.add_argument("--empm-root", type=Path, required=True)
    parser.add_argument("--deform360-root", type=Path, required=True)
    return parser.parse_args()


def set_heads_trainable(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    prefixes = (
        "phys_token_decoder",
        "E_token_decoder",
        "nu_token_decoder",
        "dpt_head",
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    selected = []
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad_(True)
            selected.append(parameter)
    return selected


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.physgm_root))

    from model.physgm import PhysGM  # type: ignore[import-not-found]

    from joint_training import UnifiedPhysGMModel
    from joint_training.data import (
        Deform360Dataset,
        EMPMDataset,
        PhysAssetsDataset,
        PhysAssetsDatasetConfig,
        build_unified_dataloader,
        move_batch_to_device,
    )
    from joint_training.data.common import ImageTransformConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    config = edict(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    image = ImageTransformConfig(resize_height=256, resize_width=256)
    datasets = {
        "physassets": Subset(
            PhysAssetsDataset(
                PhysAssetsDatasetConfig(
                    data_list=args.physassets_list,
                    num_input_views=4,
                    num_target_views=8,
                    image=image,
                )
            ),
            [0],
        ),
        "empm": Subset(
            EMPMDataset.from_root(
                args.empm_root,
                num_input_views=3,
                num_target_views=3,
                trusted_pickle=True,
                image=image,
            ),
            [0],
        ),
        "deform360": Subset(
            Deform360Dataset.from_prepared_root(
                args.deform360_root,
                num_input_views=4,
                num_target_views=8,
                rollout_filename="rollout.npz",
                image=image,
            ),
            [0],
        ),
    }
    loader, _ = build_unified_dataloader(
        datasets,
        {name: 1 for name in datasets},
        num_workers=2,
        pin_memory=True,
        shuffle=False,
    )

    physgm = PhysGM(config, device).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    status = physgm.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    trainable = set_heads_trainable(physgm)
    wrapper = UnifiedPhysGMModel(physgm).to(device).train()
    physgm.dinov3_extractor.model.eval()
    amp_dtype = torch.bfloat16 if config.amp_dtype == "bf16" else torch.float16
    torch.cuda.reset_peak_memory_stats(device)

    results = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        wrapper.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=bool(config.use_amp)
        ):
            output = wrapper(batch)
            loss = output["loss"]["total_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite wrapper loss for {batch['dataset_name']}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
        result = {
            "source": batch["dataset_name"][0],
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm.detach()),
            "renderings": list(output["physgm"]["renderings"].shape),
            "has_physics_label": bool(
                batch["supervision"]["has_physics_label"][0]
            ),
            "has_trajectory": bool(batch["supervision"]["has_trajectory"][0]),
            "simulation_attached": output["simulation"] is not None,
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    summary = {
        "status": "ok",
        "sources": [result["source"] for result in results],
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "missing_keys": list(status.missing_keys),
        "unexpected_keys": list(status.unexpected_keys),
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

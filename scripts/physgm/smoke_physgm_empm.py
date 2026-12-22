#!/usr/bin/env python3
"""Actual PhysGM physics-head -> EMPM differentiable trajectory smoke."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from easydict import EasyDict as edict
from torch.utils.data import Subset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--physgm-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deform360-root", type=Path, required=True)
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.physgm_root))

    from model.physgm import PhysGM  # type: ignore[import-not-found]
    from joint_training import (
        DualPathEMPMSimulator,
        EMPMDifferentiableSimulator,
        EMPMSimulatorConfig,
        PhysGMBackend,
        PhysGMDynamicRenderer,
        PostMPMLossRouter,
        PostMPMLossWeights,
        UnifiedDynamicModel,
    )
    from joint_training.data import (
        Deform360Dataset,
        build_unified_dataloader,
        move_batch_to_device,
    )
    from joint_training.data.common import ImageTransformConfig

    device = torch.device("cuda:0")
    config = edict(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    dataset = Deform360Dataset.from_prepared_root(
        args.deform360_root,
        num_input_views=4,
        num_target_views=4,
        rollout_filename="rollout.npz",
        max_rollout_frames=5,
        num_dynamic_frames=2 if args.dynamic else 0,
        image=ImageTransformConfig(resize_height=256, resize_width=256),
    )
    loader, _ = build_unified_dataloader(
        {"deform360": Subset(dataset, [0])},
        {"deform360": 1},
        num_workers=0,
        pin_memory=False,
        shuffle=False,
    )
    batch = move_batch_to_device(next(iter(loader)), device)

    physgm = PhysGM(config, device).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    status = physgm.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    for parameter in physgm.parameters():
        parameter.requires_grad_(False)
    trainable = []
    physics_parameters = []
    gaussian_parameters = []
    for name, parameter in physgm.named_parameters():
        prefixes = ["phys_token_decoder", "E_token_decoder", "nu_token_decoder"]
        if args.dynamic:
            prefixes.append("dpt_head")
        if name.startswith(tuple(prefixes)):
            parameter.requires_grad_(True)
            trainable.append(parameter)
            if name.startswith("dpt_head"):
                gaussian_parameters.append(parameter)
            else:
                physics_parameters.append(parameter)
    physgm.train()
    physgm.dinov3_extractor.model.eval()

    simulator_config = EMPMSimulatorConfig(
        particle_source="gaussians" if args.dynamic else "rollout",
        max_frames=2,
        max_particles=256,
        grid_size=16,
        frame_dt=1.0 / 30.0,
        sim_dt=1.0 / (6000.0 if args.dynamic else 3000.0),
        E_max_pa=1e7 if args.dynamic else 1e9,
        smooth_E_bounds=args.dynamic,
    )
    simulator = (
        DualPathEMPMSimulator(simulator_config)
        if args.dynamic
        else EMPMDifferentiableSimulator(simulator_config)
    )
    model = UnifiedDynamicModel(
        PhysGMBackend(physgm),
        simulator=simulator,
        dynamic_renderer=PhysGMDynamicRenderer() if args.dynamic else None,
        loss_router=PostMPMLossRouter(
            PostMPMLossWeights(
                trajectory=1.0,
                chamfer=1.0 if args.dynamic else 0.0,
                dynamic_rendering=1.0 if args.dynamic else 0.0,
                dynamic_opacity=0.1 if args.dynamic else 0.0,
            )
        ),
    ).to(device)
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(batch)
        loss = output["loss"]["total_loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite trajectory loss: {loss}")
    loss.backward()

    def gradient_norm(parameters):
        gradients = [parameter.grad.float().norm() for parameter in parameters if parameter.grad is not None]
        if not gradients:
            return torch.tensor(0.0, device=device)
        return torch.stack(gradients).norm()

    physics_grad_norm = gradient_norm(physics_parameters)
    gaussian_grad_norm = gradient_norm(gaussian_parameters)
    total_grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 5.0)
    result = {
        "status": "ok",
        "source": batch["dataset_name"][0],
        "trajectory_shape": list(output["simulation"]["object_points_m"].shape),
        "tracked_trajectory_shape": list(
            output["simulation"].get(
                "tracked_object_points_m", output["simulation"]["object_points_m"]
            ).shape
        ),
        "total_loss": float(loss.detach()),
        "trajectory_loss": float(output["loss"]["trajectory_loss"].detach()),
        "chamfer_loss": float(output["loss"]["chamfer_loss"].detach()),
        "dynamic_rendering_loss": float(
            output["loss"]["dynamic_rendering_loss"].detach()
        ),
        "physics_head_grad_norm": float(physics_grad_norm.detach()),
        "gaussian_head_grad_norm": float(gaussian_grad_norm.detach()),
        "total_grad_norm": float(total_grad_norm.detach()),
        "E_pa": float(output["simulation"]["E_pa"][0].detach()),
        "nu": float(output["simulation"]["nu"][0].detach()),
        "missing_keys": list(status.missing_keys),
        "unexpected_keys": list(status.unexpected_keys),
    }
    required_norms = [physics_grad_norm]
    if args.dynamic:
        required_norms.append(gaussian_grad_norm)
    if any(not torch.isfinite(norm) or norm <= 0 for norm in required_norms):
        raise RuntimeError(f"Invalid physics-head gradient: {result}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

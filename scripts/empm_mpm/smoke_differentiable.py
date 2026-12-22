#!/usr/bin/env python3
"""Tiny CUDA smoke for the vendored EMPM differentiable MPM adapter."""

from __future__ import annotations

import json

import torch

from joint_training import EMPMDifferentiableSimulator, EMPMSimulatorConfig


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    base = torch.tensor(
        [
            [-0.02, -0.02, 0.00],
            [-0.02, 0.02, 0.00],
            [0.02, -0.02, 0.00],
            [0.02, 0.02, 0.00],
            [-0.02, -0.02, 0.04],
            [-0.02, 0.02, 0.04],
            [0.02, -0.02, 0.04],
            [0.02, 0.02, 0.04],
        ],
        device=device,
    )
    target = base.view(1, 1, 8, 3).repeat(1, 3, 1, 1)
    controller = torch.tensor(
        [
            [[-0.04, -0.04, 0.02], [-0.04, 0.04, 0.02], [-0.03, -0.04, 0.02], [-0.03, 0.04, 0.02]],
            [[-0.03, -0.04, 0.02], [-0.03, 0.04, 0.02], [-0.02, -0.04, 0.02], [-0.02, 0.04, 0.02]],
            [[-0.02, -0.04, 0.02], [-0.02, 0.04, 0.02], [-0.01, -0.04, 0.02], [-0.01, 0.04, 0.02]],
        ],
        device=device,
    ).unsqueeze(0)
    xyz = base.clone().unsqueeze(0).requires_grad_()
    e_mu = torch.tensor([-1.0], device=device, requires_grad=True)
    nu_mu = torch.tensor([-0.5], device=device, requires_grad=True)
    backend = {
        "gaussians": {"xyz": xyz, "opacity": torch.ones(1, 8, 1, device=device)},
        "phys_logits": torch.zeros(1, 14, device=device),
        "E_mu": e_mu,
        "E_var": torch.ones(1, device=device),
        "nu_mu": nu_mu,
        "nu_var": torch.ones(1, device=device),
    }
    identity = torch.eye(4, device=device).unsqueeze(0)
    batch = {
        "metric": {"model_to_world": identity, "world_to_model": identity},
        "rollout": {
            "object_points_m": target,
            "controller_points_m": controller,
        },
    }
    simulator = EMPMDifferentiableSimulator(
        EMPMSimulatorConfig(
            particle_source="gaussians",
            max_frames=3,
            max_particles=8,
            grid_size=16,
            frame_dt=0.01,
            sim_dt=0.005,
            controller_points_per_gripper=4,
        )
    ).to(device)
    output = simulator(backend, batch)
    predicted = output["object_points_m"]
    deformation = output["deformation_gradients_model"]
    loss = (predicted - target).square().mean() + 1e-3 * deformation.square().mean()
    loss.backward()
    result = {
        "status": "ok",
        "trajectory_shape": list(predicted.shape),
        "loss": float(loss.detach()),
        "E_grad": None if e_mu.grad is None else float(e_mu.grad),
        "nu_grad": None if nu_mu.grad is None else float(nu_mu.grad),
        "xyz_grad_norm": None
        if xyz.grad is None
        else float(torch.linalg.vector_norm(xyz.grad)),
    }
    if any(result[key] is None for key in ("E_grad", "nu_grad", "xyz_grad_norm")):
        raise RuntimeError(f"Missing differentiable MPM gradient: {result}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

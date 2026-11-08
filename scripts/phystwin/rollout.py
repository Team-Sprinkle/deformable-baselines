"""Full 50-frame spring-mass rollout with released rope data and checkpoint."""

import json
from pathlib import Path
import runpy

import numpy as np
import torch
import warp as wp

context = runpy.run_path("/workspace/sample_step.py")
sim = context["sim"]
trainer = context["trainer"]
output_dir = context["output_dir"]

sim.set_init_state(sim.wp_init_vertices, sim.wp_init_velocities,
                   pure_inference=True)
trajectory = [wp.to_torch(sim.wp_states[0].wp_x,
                          requires_grad=False).detach().cpu().clone()]
for frame in range(1, trainer.dataset.frame_len):
    sim.set_controller_target(frame, pure_inference=True)
    sim.step()
    positions = wp.to_torch(sim.wp_states[-1].wp_x,
                            requires_grad=False).detach().cpu().clone()
    assert torch.isfinite(positions).all().item(), f"nonfinite frame {frame}"
    trajectory.append(positions)
    sim.set_init_state(sim.wp_states[-1].wp_x,
                       sim.wp_states[-1].wp_v, pure_inference=True)

array = torch.stack(trajectory).numpy()
assert array.shape[0] == trainer.dataset.frame_len
movement = float(np.max(np.abs(array[-1] - array[0])))
assert movement > 0
saved = output_dir / f"checkpoint_rollout_{len(array)}frames.npy"
np.save(saved, array)
print(json.dumps({"status": "PASS", "case": "single_lift_rope",
                  "frames": len(array), "particles": array.shape[1],
                  "substeps_per_frame": sim.num_substeps,
                  "max_final_displacement_m": movement,
                  "output": str(saved)}, indent=2))

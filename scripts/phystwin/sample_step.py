"""One PhysTwin physics step using released rope data and trained parameters."""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import warp as wp

from qqtt import InvPhyTrainerWarp
from qqtt.utils import cfg


case = "single_lift_rope"
root = Path("/workspace/sample")
scene = root / "data/different_types" / case
checkpoint = root / "experiments" / case / "train/best_199.pth"
optimal = root / "experiments_optimization" / case / "optimal_params.pkl"
output_dir = Path("/workspace/outputs") / case
output_dir.mkdir(parents=True, exist_ok=True)

cfg.load_from_yaml("configs/real.yaml")
with optimal.open("rb") as source:
    cfg.set_optimal_params(pickle.load(source))
cfg.use_graph = False
cfg.num_substeps = int(os.environ.get("PHYSTWIN_SUBSTEPS", "2"))
cfg.device = "cuda:0"

trainer = InvPhyTrainerWarp(
    data_path=str(scene / "final_data.pkl"),
    base_dir=str(output_dir),
    pure_inference_mode=True,
)
weights = torch.load(checkpoint, map_location="cuda:0", weights_only=False)
sim = trainer.simulator
assert len(weights["spring_Y"]) == sim.n_springs
sim.set_spring_Y(torch.log(weights["spring_Y"]).detach().clone())
sim.set_collide(weights["collide_elas"].detach().clone(),
                weights["collide_fric"].detach().clone())
sim.set_collide_object(weights["collide_object_elas"].detach().clone(),
                       weights["collide_object_fric"].detach().clone())

sim.set_init_state(sim.wp_init_vertices, sim.wp_init_velocities,
                   pure_inference=True)
before = wp.to_torch(sim.wp_states[0].wp_x, requires_grad=False).clone()
sim.set_controller_target(1, pure_inference=True)
sim.step()
after = wp.to_torch(sim.wp_states[-1].wp_x, requires_grad=False).clone()
assert after.is_cuda and torch.isfinite(after).all().item()
movement = (after - before).abs().max().item()
assert movement > 0
saved = output_dir / f"checkpoint_step_{sim.num_substeps}.npy"
np.save(saved, after.detach().cpu().numpy())
print(json.dumps({"status": "PASS", "case": case,
                  "gpu": torch.cuda.get_device_name(0),
                  "particles": int(after.shape[0]),
                  "springs": sim.n_springs,
                  "substeps": sim.num_substeps,
                  "max_displacement_m": movement,
                  "output": str(saved)}, indent=2))

import json
from pathlib import Path
import sys
import types

import numpy as np
import torch
import warp as wp

assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (12, 0)
assert (torch.ones(8, device="cuda") * 2).sum().item() == 16

# Import the upstream simulator without loading the unrelated interactive UI.
root = Path("/workspace/PhysTwin/qqtt")
for name, path in (("qqtt", root), ("qqtt.model", root / "model"),
                   ("qqtt.model.diff_simulator", root / "model/diff_simulator")):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
utils = types.ModuleType("qqtt.utils")
utils.cfg = types.SimpleNamespace(data_type="synthetic", use_graph=False,
                                  device="cuda:0", collision_learn=False)
utils.logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
sys.modules["qqtt.utils"] = utils

from qqtt.model.diff_simulator.spring_mass_warp import SpringMassSystemWarp

vertices = torch.tensor([[0.4, 0.4, 0.5], [0.5, 0.4, 0.5],
                         [0.4, 0.5, 0.5], [0.5, 0.5, 0.5]], device="cuda")
springs = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3]],
                       dtype=torch.int32, device="cuda")
rest = torch.full((4,), 0.1, device="cuda")
masses = torch.ones(4, device="cuda")
target = torch.stack((vertices, vertices), dim=0)
sim = SpringMassSystemWarp(
    init_vertices=vertices, init_springs=springs,
    init_rest_lengths=rest, init_masses=masses,
    dt=0.001, num_substeps=2, spring_Y=3000.0,
    collide_elas=0.5, collide_fric=0.3,
    dashpot_damping=100.0, drag_damping=3.0,
    num_object_points=4, gt_object_points=target,
    disable_backward=True,
)
sim.set_init_state(sim.wp_init_vertices, sim.wp_init_velocities, pure_inference=True)
sim.step()
result = wp.to_torch(sim.wp_states[-1].wp_x).clone()
assert result.is_cuda and torch.isfinite(result).all().item()
movement = (result - vertices).abs().max().item()
assert movement > 0
output = Path("/workspace/outputs/phystwin_spring_smoke.npy")
np.save(output, result.detach().cpu().numpy())
print(json.dumps({"status": "PASS", "gpu": torch.cuda.get_device_name(0),
                  "torch": torch.__version__, "warp": wp.__version__,
                  "max_displacement_m": movement, "output": str(output)}, indent=2))

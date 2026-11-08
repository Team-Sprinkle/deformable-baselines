import json
from pathlib import Path
import sys
import types

import numpy as np
import torch
import warp as wp

# The repository's top-level package eagerly imports the RGB-D training stack.
# Load the physics package directly so this test only needs simulation dependencies.
root = Path("/workspace/empm/phys_sim")
for name, path in (
    ("phys_sim", root),
    ("phys_sim.diff_simulator", root / "diff_simulator"),
    ("phys_sim.diff_simulator.warp_mpm", root / "diff_simulator/warp_mpm"),
):
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package

from phys_sim.diff_simulator.warp_mpm.warp_mpm_wrapper import WarpMPMWrapper


def main():
    assert torch.cuda.is_available(), "PyTorch CUDA unavailable"
    assert torch.cuda.get_device_capability(0) == (12, 0)
    torch_test = (torch.ones(8, device="cuda") * 2).sum().item()
    assert torch_test == 16
    wp.init()
    device = wp.get_device("cuda:0")
    print("torch", torch.__version__, "CUDA", torch.version.cuda)
    print("warp", wp.__version__, "device", device)

    points = np.array([[x, y, z] for x in (0.45, 0.5, 0.55)
                       for y in (0.45, 0.5, 0.55)
                       for z in (0.45, 0.5, 0.55)], dtype=np.float32)
    sim = WarpMPMWrapper(grid_size=24, grid_lim=1.0, frame_dt=0.001,
                         sim_dt=0.001, device="cuda:0")
    sim.add_particles(points)
    sim.initialize()
    trajectory = sim.advance_to(n_frames=2)
    assert trajectory.shape == (3, 27, 3)
    assert torch.isfinite(trajectory).all().item()
    displacement = (trajectory[-1] - trajectory[0]).abs().max().item()
    assert displacement > 0, "MPM step did not move particles"
    out = Path("/workspace/outputs/trajectory.npy")
    np.save(out, trajectory.detach().cpu().numpy())
    result = {"status": "PASS", "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "warp": wp.__version__,
              "gpu": torch.cuda.get_device_name(0),
              "max_displacement_m": displacement,
              "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(0),
              "output": str(out)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

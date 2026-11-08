"""Render the released rope Gaussian scene from an official calibrated view."""

import glob
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from qqtt import InvPhyTrainerWarp
from qqtt.utils import cfg
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene.gaussian_model import GaussianModel


root = Path("/workspace/sample")
scene = root / "data/different_types/single_lift_rope"
with (scene / "metadata.json").open() as source:
    metadata = json.load(source)
with (root / "experiments_optimization/single_lift_rope/optimal_params.pkl").open("rb") as source:
    optimal = pickle.load(source)
cfg.load_from_yaml("configs/real.yaml")
cfg.set_optimal_params(optimal)

point_cloud = glob.glob(str(root / "gaussian_output/single_lift_rope/**/point_cloud/iteration_10000/point_cloud.ply"), recursive=True)
assert len(point_cloud) == 1, point_cloud
gaussians = GaussianModel(sh_degree=3)
gaussians.load_ply(point_cloud[0])

width, height = (int(value // 2) for value in metadata["WH"])
intrinsic = np.asarray(metadata["intrinsics"][0], dtype=np.float32).copy()
intrinsic[:2] /= 2
with (scene / "calibrate.pkl").open("rb") as source:
    w2c = np.linalg.inv(np.asarray(pickle.load(source)[0], dtype=np.float32))
view = InvPhyTrainerWarp._create_gs_view(None, w2c, intrinsic, height, width)
pipe = SimpleNamespace(debug=False, antialiasing=False,
                       compute_cov3D_python=False, convert_SHs_python=False)
background = torch.ones(3, device="cuda")
output = Path("/workspace/outputs/single_lift_rope")
output.mkdir(parents=True, exist_ok=True)
renderers = [("native", False)]
if os.environ.get("PHYSTWIN_GSPLAT") == "1":
    renderers.append(("gsplat", True))
for name, use_gsplat in renderers:
    if use_gsplat and gaussians._scaling.shape[1] == 1:
        gaussians._scaling = torch.nn.Parameter(
            gaussians._scaling.detach().repeat(1, 3), requires_grad=False)
    with torch.no_grad():
        result = render(view, gaussians, pipe, background, use_gsplat=use_gsplat)
    rgb = result["render"][:3]
    assert rgb.is_cuda and torch.isfinite(rgb).all().item()
    assert float(rgb.min()) < 0.99, "render is blank"
    pixels = (rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    path = output / f"gaussian_{name}.png"
    Image.fromarray(pixels).save(path)
    print(json.dumps({"status": "PASS", "renderer": name,
                      "gaussians": int(gaussians.get_xyz.shape[0]),
                      "shape": list(rgb.shape), "min": float(rgb.min()),
                      "max": float(rgb.max()), "output": str(path)}))

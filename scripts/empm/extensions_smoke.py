import json

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from simple_knn._C import distCUDA2

assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (12, 0)
points = torch.rand(64, 3, device="cuda", dtype=torch.float32).contiguous()
dist = distCUDA2(points)
assert dist.is_cuda and dist.shape == (64,)
assert torch.isfinite(dist).all().item()

identity = torch.eye(4, device="cuda", dtype=torch.float32)
settings = GaussianRasterizationSettings(
    image_height=16, image_width=16, tanfovx=1.0, tanfovy=1.0,
    bg=torch.zeros(3, device="cuda"), scale_modifier=1.0,
    viewmatrix=identity, projmatrix=identity, sh_degree=0,
    campos=torch.zeros(3, device="cuda"), prefiltered=False,
    debug=False, antialiasing=False,
)
visible = GaussianRasterizer(settings).markVisible(
    torch.tensor([[0.0, 0.0, 0.5]], device="cuda", dtype=torch.float32)
)
assert visible.is_cuda and visible.shape == (1,)
image, radii, invdepth = GaussianRasterizer(settings)(
    means3D=torch.tensor([[0.0, 0.0, 0.5]], device="cuda"),
    means2D=torch.zeros((1, 3), device="cuda"),
    opacities=torch.tensor([[0.9]], device="cuda"),
    colors_precomp=torch.tensor([[1.0, 0.0, 0.0]], device="cuda"),
    scales=torch.tensor([[0.05, 0.05, 0.05]], device="cuda"),
    rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
)
assert image.is_cuda and image.shape == (3, 16, 16)
assert torch.isfinite(image).all().item()
torch.cuda.synchronize()
print(json.dumps({"status": "PASS", "gpu": torch.cuda.get_device_name(0),
                  "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                  "simple_knn_dist_min": float(dist.min().item()),
                  "simple_knn_dist_max": float(dist.max().item()),
                  "rasterizer_visible": visible.cpu().tolist(),
                  "rendered_pixel_max": float(image.max().item()),
                  "rendered_radius": radii.cpu().tolist()}, indent=2))

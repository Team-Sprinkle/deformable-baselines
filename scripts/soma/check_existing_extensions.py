import json
import torch
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

assert torch.cuda.get_device_capability(0) == (12, 0)
points = torch.tensor([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.],
                       [1., 1., 1.]], device='cuda')
dist = distCUDA2(points.contiguous())
assert dist.is_cuda and torch.isfinite(dist).all()

settings = GaussianRasterizationSettings(
    image_height=16, image_width=16, tanfovx=1., tanfovy=1.,
    bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
    viewmatrix=torch.eye(4, device='cuda'),
    projmatrix=torch.eye(4, device='cuda'), sh_degree=0,
    campos=torch.zeros(3, device='cuda'), prefiltered=False,
    debug=False, antialiasing=False)
means = torch.tensor([[0., 0., 1.]], device='cuda', requires_grad=True)
result = GaussianRasterizer(settings)(
    means3D=means, means2D=torch.zeros_like(means),
    opacities=torch.ones(1, 1, device='cuda'),
    colors_precomp=torch.ones(1, 3, device='cuda'),
    scales=torch.full((1, 3), .1, device='cuda'),
    rotations=torch.tensor([[1., 0., 0., 0.]], device='cuda'))
assert result[0].is_cuda and torch.isfinite(result[0]).all()
result[0].sum().backward()
assert means.grad is not None and torch.isfinite(means.grad).all()
print(json.dumps({'gpu': torch.cuda.get_device_name(0),
                  'simple_knn_dist': dist.tolist(),
                  'raster_result_shapes': [list(x.shape) for x in result],
                  'raster_sum': result[0].sum().item(),
                  'raster_backward': 'PASS'}))

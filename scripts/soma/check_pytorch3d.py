import json
import torch
from pytorch3d.ops import knn_points

assert torch.cuda.get_device_capability(0) == (12, 0)
x = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]], device='cuda', requires_grad=True)
y = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]], device='cuda')
result = knn_points(x, y, K=2, return_nn=True)
assert result.dists.is_cuda and result.idx.is_cuda
assert result.dists.shape == (1, 2, 2)
result.dists.sum().backward()
assert x.grad is not None and torch.isfinite(x.grad).all()
print(json.dumps({'torch': torch.__version__,
                  'dists': result.dists.tolist(),
                  'indices': result.idx.tolist(),
                  'backward': 'PASS'}))

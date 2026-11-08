import json
import torch
import mmcv
from mmcv.runner import BaseModule, EpochBasedRunner
from mmcv.cnn import ConvModule
from mmcv.ops import QueryAndGroup, grouping_operation, furthest_point_sample, knn, three_nn

assert mmcv.__version__ == '1.7.2'
assert torch.cuda.get_device_capability(0) == (12, 0)
xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                     [1., 1., 0.]]], device='cuda')
features = torch.arange(8, device='cuda', dtype=torch.float32).view(1, 2, 4)
fps = furthest_point_sample(xyz.contiguous(), 2)
assert fps.is_cuda and fps.shape == (1, 2)
idx = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.int32, device='cuda')
grouped = grouping_operation(features.contiguous(), idx.contiguous())
assert grouped.is_cuda and grouped.shape == (1, 2, 2, 2)
query = QueryAndGroup(max_radius=2., sample_num=3, return_grouped_idx=True)
q_result = query(xyz.contiguous(), xyz[:, :2].contiguous(), features.contiguous())
distance, near_idx = three_nn(xyz[:, :2].contiguous(), xyz.contiguous())
assert distance.is_cuda and near_idx.is_cuda
knn_idx = knn(2, xyz.contiguous(), xyz[:, :2].contiguous())
assert knn_idx.is_cuda
print(json.dumps({'torch': torch.__version__, 'mmcv': mmcv.__version__,
                  'fps': fps.tolist(), 'grouped_sum': grouped.sum().item(),
                  'query_shapes': [list(x.shape) for x in q_result],
                  'three_nn_distance': distance.tolist(),
                  'knn_shape': list(knn_idx.shape)}))

import json
import dgl
import dgl.function as fn
import torch

assert torch.cuda.get_device_capability(0) == (12, 0)
g = dgl.graph(([0, 1, 2], [1, 2, 0]), num_nodes=3).to('cuda')
g.ndata['x'] = torch.arange(6, dtype=torch.float32, device='cuda').view(3, 2)
g.update_all(fn.copy_u('x', 'm'), fn.sum('m', 'h'))
result = g.ndata['h']
assert result.is_cuda
assert result.tolist() == [[4., 5.], [0., 1.], [2., 3.]]
print(json.dumps({'dgl': dgl.__version__, 'torch': torch.__version__,
                  'gpu': torch.cuda.get_device_name(0),
                  'message_sum': result.tolist()}))

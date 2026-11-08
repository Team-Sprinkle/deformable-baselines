import json
import sys
import torch
from mmcv import Config
from mmgs.models import build_simulator

assert torch.cuda.get_device_capability(0) == (12, 0)
stage = sys.argv[1] if len(sys.argv) > 1 else 'stage1'
assert stage in ('stage1', 'stage2')
cfg = Config.fromfile(f'/workspace/SoMA/configs/SoMA/cloth_lift_{stage}.py')
model = build_simulator(cfg.model).cuda()
model.init_weights()
torch.cuda.synchronize()
print(json.dumps({'stage': stage, 'model': type(model).__name__,
                  'parameters': sum(p.numel() for p in model.parameters()),
                  'scenes': list(model.gs_scene_dict.keys()),
                  'cache_entries': len(getattr(model, 'scene_init_pos', {})),
                  'gpu': torch.cuda.get_device_name(0),
                  'memory_peak_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1)}))

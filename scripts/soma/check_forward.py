import json
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmgs.datasets import build_dataset
from mmgs.models import build_simulator

assert torch.cuda.get_device_capability(0) == (12, 0)
cfg = Config.fromfile('/workspace/SoMA/configs/SoMA/cloth_lift_stage1.py')
cfg.data.train.dataset.env_cfg.update(
    split_list={'left_lift_1': [[0, 20]]}, max_frame=2,
    max_cam_num=1, max_cam_total=1)
cfg.model.train_cfg.update(step_initial=1, max_rollout_step=1)

dataset = build_dataset(cfg.data.train.dataset)
batch = dataset.collate([dataset[0]], samples_per_gpu=1)
model = build_simulator(cfg.model).cuda()
model.set_dataloader_info([None])
model.train()
parallel = MMDataParallel(model, device_ids=[0])
losses = parallel(return_loss=True, num_epoch=0, num_iter=0, **batch)
assert isinstance(losses, dict) and losses
values = {k: float(v.detach().float().mean().cpu()) for k, v in losses.items()}
assert all(torch.isfinite(torch.tensor(v)) for v in values.values())
torch.cuda.synchronize()
print(json.dumps({'model': type(model).__name__, 'scene': batch['meta']['scene_name'],
                  'dataset_len': len(dataset), 'losses': values,
                  'gpu_peak_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1)}))

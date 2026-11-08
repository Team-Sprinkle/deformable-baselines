import json
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_optimizer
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
model.init_weights()
model.train()
parallel = MMDataParallel(model, device_ids=[0])
optimizer = build_optimizer(parallel, cfg.optimizer)
optimizer.zero_grad(set_to_none=True)
result = parallel.train_step(batch, optimizer, num_epoch=0, num_iter=0)
loss = result['loss']
assert torch.isfinite(loss)
loss.backward()
parameter = next(p for p in model.parameters()
                 if p.grad is not None and torch.isfinite(p.grad).all()
                 and p.grad.abs().sum() > 0)
before = parameter.detach().clone()
optimizer.step()
torch.cuda.synchronize()
delta = (parameter.detach() - before).abs().max().item()
assert delta > 0
print(json.dumps({'model': type(model).__name__,
                  'loss': loss.detach().item(),
                  'updated_parameter_max_delta': delta,
                  'gpu_peak_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  'num_samples': result['num_samples']}))

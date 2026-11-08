import json
from mmcv import Config
from mmgs.datasets import build_dataset

cfg = Config.fromfile('/workspace/SoMA/configs/SoMA/cloth_lift_stage1.py')
dataset_cfg = cfg.data.train.dataset
env = dataset_cfg.env_cfg
env['split_list'] = {'left_lift_1': [[0, 20]]}
env['max_frame'] = 2
env['max_cam_num'] = 1
env['max_cam_total'] = 1
dataset = build_dataset(dataset_cfg)
item = dataset[0]
batch = dataset.collate([item], samples_per_gpu=1)
print(json.dumps({'dataset_len': len(dataset),
                  'scene': batch['meta']['scene_name'],
                  'seq_idx': batch['meta']['seq_idx'].tolist(),
                  'images': [list(x.shape) for x in batch['inputs']['img']],
                  'labels': [list(x.shape) for x in batch['gt_label']],
                  'controller': list(batch['inputs']['controller_trajectory'].shape)}))

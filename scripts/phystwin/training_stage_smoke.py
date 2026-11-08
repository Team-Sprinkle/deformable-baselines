#!/usr/bin/env python3
"""Run one bounded PhysTwin optimization generation and one gradient epoch.

Only diagnostic video rendering is suppressed for headless execution. The
official optimizer and trainer implement the physics and gradient updates.
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

from qqtt import InvPhyTrainerWarp, OptimizerCMA
from qqtt.data import RealData
from qqtt.utils import cfg, logger
from qqtt.engine import trainer_warp


parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=("cma", "gradient"))
parser.add_argument("--source", type=Path, default=Path("/workspace/PhysTwin"))
parser.add_argument("--data", type=Path, default=Path("/workspace/sample/data/different_types"))
args = parser.parse_args()
case = "single_lift_rope"
case_data = args.data / case
cfg.load_from_yaml(str(args.source / "configs/real.yaml"))

with (case_data / "calibrate.pkl").open("rb") as handle:
    c2ws = pickle.load(handle)
cfg.c2ws = np.array(c2ws)
cfg.w2cs = np.array([np.linalg.inv(c2w) for c2w in c2ws])
with (case_data / "metadata.json").open() as handle:
    metadata = json.load(handle)
cfg.intrinsics = np.array(metadata["intrinsics"])
cfg.WH = metadata["WH"]
cfg.overlay_path = str(case_data / "color")
# The official dataset constructor writes a ground-truth Open3D video even
# with visualize=False. Skip only that diagnostic output in a headless run.
RealData.visualize_data = lambda self, visualize=False, save_gt=True: None

root = Path("/workspace/outputs/training_smoke")
if args.stage == "cma":
    base_dir = root / "experiments_optimization" / case
    logger.set_log_file(path=str(base_dir), name="optimize_cma_log")
    optimizer = OptimizerCMA(
        data_path=str(case_data / "final_data.pkl"),
        base_dir=str(base_dir),
        train_frame=2,
    )
    # The initial/final videos otherwise simulate the entire 50-frame sequence.
    # Their loss call uses the same two training frames as the CMA population.
    official_error_func = optimizer.error_func
    optimizer.error_func = lambda parameters, visualize=False, video_path=None: official_error_func(
        parameters, visualize=False, video_path=None
    )
    optimizer.optimize(max_iter=1)
    output = base_dir / "optimal_params.pkl"
else:
    base_dir = root / "experiments" / case
    optimal = root / "experiments_optimization" / case / "optimal_params.pkl"
    with optimal.open("rb") as handle:
        cfg.set_optimal_params(pickle.load(handle))
    cfg.iterations = 1
    os.environ.setdefault("WANDB_MODE", "disabled")
    logger.set_log_file(path=str(base_dir), name="inv_phy_log")
    trainer = InvPhyTrainerWarp(
        data_path=str(case_data / "final_data.pkl"),
        base_dir=str(base_dir),
        train_frame=2,
    )
    trainer.visualize_sim = lambda *unused_args, **unused_kwargs: None
    trainer_warp.wandb.Video = lambda *unused_args, **unused_kwargs: None
    trainer.train()
    output = base_dir / "train" / "best_0.pth"

if not output.is_file():
    raise SystemExit(f"Missing output: {output}")
if args.stage == "gradient":
    import torch

    checkpoint = torch.load(output, map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 0
    assert torch.isfinite(checkpoint["spring_Y"]).all()
    assert checkpoint["spring_Y"].numel() > 0
    print(f"Validated {checkpoint['spring_Y'].numel()} finite spring parameters")
print(f"PASS {args.stage}: {output} ({output.stat().st_size} bytes)")

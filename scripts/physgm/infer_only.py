#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import time

import torch
import yaml
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from data.dataset_infer import Dataset
from model.physgm import PhysGM


CLASS_TO_MATERIAL = {
    0: "Wood", 1: "Metal", 2: "Plastic", 3: "Glass", 4: "Fabric",
    5: "Leather", 6: "Ceramic", 7: "Stone", 8: "Rubber", 9: "Paper",
    10: "Sand", 11: "Snow", 12: "Plasticine", 13: "Foam",
}
SIM_MATERIAL = {
    "Wood": "metal", "Metal": "metal", "Plastic": "metal",
    "Glass": "metal", "Fabric": "foam", "Leather": "foam",
    "Ceramic": "metal", "Stone": "metal", "Rubber": "jelly",
    "Paper": "foam", "Sand": "sand", "Snow": "snow",
    "Plasticine": "plasticine", "Foam": "foam",
}
E_MEAN, E_STD = 7.387210, 2.456477
NU_MEAN, NU_STD = 0.398, 0.111


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scene-name", default="cake")
    parser.add_argument("--template-config")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"), default="fp16")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = edict(yaml.safe_load(handle))
    config.evaluation = True

    torch.backends.cuda.matmul.allow_tf32 = bool(config.get("use_tf32", True))
    torch.backends.cudnn.allow_tf32 = bool(config.get("use_tf32", True))
    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)

    model = PhysGM(config, device=args.device).to(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    status = model.load_state_dict(state, strict=False)
    if status.missing_keys or status.unexpected_keys:
        raise RuntimeError(
            f"checkpoint mismatch: missing={status.missing_keys}, "
            f"unexpected={status.unexpected_keys}"
        )
    del checkpoint, state
    model.eval()

    dataset = Dataset(config)
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(args.device)

    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    torch.cuda.synchronize(args.device)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=amp_dtype
    ):
        result = model(batch)
    torch.cuda.synchronize(args.device)
    elapsed = time.perf_counter() - started

    e_norm = result["E_mu"][0].float().item()
    e_value = round((10 ** (e_norm * E_STD + E_MEAN)) * 0.1, 2)
    nu_norm = result["nu_mu"][0].float().item()
    nu_value = round(nu_norm * NU_STD + NU_MEAN, 4)
    material_index = int(torch.argmax(result["phys_logits"][0].float()).item())
    material = CLASS_TO_MATERIAL[material_index]

    scene_dir = os.path.join(args.output_dir, args.scene_name)
    os.makedirs(scene_dir, exist_ok=True)
    physical = {"E": e_value, "nu": nu_value, "material": material}
    with open(os.path.join(scene_dir, "predicted_phys.json"), "w") as handle:
        json.dump(physical, handle, indent=2)

    if args.template_config:
        with open(args.template_config, "r", encoding="utf-8") as handle:
            simulation_config = json.load(handle)
        simulation_config["E"] = e_value
        simulation_config["nu"] = nu_value
        simulation_config["material"] = SIM_MATERIAL[material]
        with open(
            os.path.join(scene_dir, "sim_config_merged.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(simulation_config, handle, indent=2)

    model.save_visualization(
        batch, result, scene_dir, save_gaussian=True, save_video=False
    )
    for root, _, files in os.walk(scene_dir):
        for filename in files:
            if filename.endswith(".ply") and filename != "point_clouds.ply":
                shutil.move(
                    os.path.join(root, filename),
                    os.path.join(scene_dir, "point_clouds.ply"),
                )

    summary = {
        "scene": args.scene_name,
        "checkpoint": os.path.basename(args.checkpoint),
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "torch": torch.__version__,
        "elapsed_seconds": elapsed,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(args.device)),
        "physical": physical,
    }
    with open(os.path.join(scene_dir, "run_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Load one actual batch from each unified training data source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.data import Subset

from joint_training.data import (
    Deform360Dataset,
    EMPMDataset,
    EMPMDatasetConfig,
    PhysAssetsDataset,
    PhysAssetsDatasetConfig,
    build_unified_dataloader,
    extract_physgm_batch,
)
from joint_training.data.common import ImageTransformConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--physassets-list", required=True)
    parser.add_argument("--empm-root", required=True)
    parser.add_argument("--deform360-root", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--physassets-samples", type=int, default=1)
    parser.add_argument("--empm-samples", type=int, default=1)
    parser.add_argument("--deform360-samples", type=int, default=1)
    args = parser.parse_args()
    if args.image_size <= 0 or args.num_workers < 0:
        parser.error("--image-size must be positive and --num-workers non-negative")
    sample_counts = {
        "physassets": args.physassets_samples,
        "empm": args.empm_samples,
        "deform360": args.deform360_samples,
    }
    if any(count <= 0 for count in sample_counts.values()):
        parser.error("Every source sample count must be positive")

    image = ImageTransformConfig(
        resize_height=args.image_size,
        resize_width=args.image_size,
    )
    physassets = PhysAssetsDataset(
        PhysAssetsDatasetConfig(
            data_list=args.physassets_list,
            num_input_views=4,
            num_target_views=8,
            image=image,
        )
    )
    empm_root = Path(args.empm_root)
    empm_dirs = sorted(path.parent for path in empm_root.glob("*/metadata.json"))
    empm = EMPMDataset(
        EMPMDatasetConfig(
            sequence_dirs=empm_dirs,
            num_input_views=3,
            num_target_views=3,
            trusted_pickle=True,
            image=image,
        )
    )
    deform360 = Deform360Dataset.from_prepared_root(
        args.deform360_root,
        num_input_views=4,
        num_target_views=8,
        rollout_filename="rollout.npz",
        image=image,
    )
    smoke_sources = {
        "physassets": Subset(physassets, range(sample_counts["physassets"])),
        "empm": Subset(empm, range(sample_counts["empm"])),
        "deform360": Subset(deform360, range(sample_counts["deform360"])),
    }
    loader, _ = build_unified_dataloader(
        smoke_sources,
        {name: 1 for name in smoke_sources},
        num_workers=args.num_workers,
        pin_memory=False,
        shuffle=False,
    )

    seen = []
    for batch in loader:
        model_batch = extract_physgm_batch(batch)
        source = batch["dataset_name"][0]
        seen.append(source)
        rollout = batch["rollout"]["object_points_m"]
        print(
            json.dumps(
                {
                    "source": source,
                    "input_images": list(model_batch["input_images"].shape),
                    "target_images": list(model_batch["test_images"].shape),
                    "has_physics_label": bool(
                        batch["supervision"]["has_physics_label"][0]
                    ),
                    "has_trajectory": bool(
                        batch["supervision"]["has_trajectory"][0]
                    ),
                    "object_trajectory": None
                    if rollout is None
                    else list(rollout.shape),
                },
                sort_keys=True,
            )
        )
    expected = [
        source
        for source in smoke_sources
        for _ in range(sample_counts[source])
    ]
    if seen != expected:
        raise RuntimeError(f"Expected source order {expected}, got {seen}")


if __name__ == "__main__":
    main()

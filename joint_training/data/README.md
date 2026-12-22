# Unified PhysGM data interface

The adapters in this directory keep PhysGM's flat model inputs stable while
adding metric camera transforms, optional trajectory targets, depth/tactile
observations, and explicit supervision flags.

All adapters return the same top-level PhysGM keys:

```text
input_images, input_intr, input_c2ws
test_images, test_intr, test_c2ws
pos_avg_inv, scene_scale
physical_class, E, nu
```

The additional blocks are:

- `metric`: unnormalized camera poses plus exact `world_to_model` and inverse.
- `physics`: raw and normalized physical labels; values are absent when the
  source has no ground-truth label.
- `rollout`: metric object/controller trajectories and validity masks.
- `aux`: depth and tactile observations that do not enter the initial backbone.
- `supervision`: boolean loss-routing flags. Never infer label validity from a
  numeric placeholder.

`PhysAssetsDataset` reads the released PhysGM scene-list/JSON layout.
`EMPMDataset` reads released RGB-D sequences and enables trajectory supervision
only when preprocessing has produced `final_data.pkl`. `Deform360Dataset`
expects an aligned episode from the official Deform360 package. Rollouts may be
the legacy trusted `final_data.pkl` or a pickle-free `rollout.npz`.

Use `UnifiedDataset`, `HomogeneousBatchSampler`, and `unified_collate` together.
Different sources are never mixed within one batch. Keep EMPM and Deform360 at
batch size one until a deliberate point/time padding policy is implemented.

Build the PhysAssets scene list once after extraction:

```bash
python scripts/data/build_physassets_manifest.py \
  --root /path/to/PhysAssets/data/gobjaverse-process \
  --output /path/to/PhysAssets/physassets-scenes.txt
```

```python
from torch.utils.data import DataLoader
from joint_training.data import (
    build_unified_dataloader,
)

loader, batch_sampler = build_unified_dataloader({
    "physassets": physassets,
    "empm": empm,
    "deform360": deform360,
},
    {"physassets": 4, "empm": 1, "deform360": 1},
)
```

The upstream PhysGM implementation does not consume `supervision` masks in its
internal physical losses. A joint trainer must route/mask image, material, and
trajectory losses explicitly; do not enable its unconditional material losses
for batches whose `has_physics_label` flag is false.

Trajectory targets remain in metres. Use `transform_points()` with
`batch["metric"]["world_to_model"]` only at the PhysGM↔MPM boundary; this keeps
metric ground truth intact and makes coordinate conversion explicit.

For a size-bounded Deform360 processed proof of concept, the pinned config at
`configs/joint_training/deform360_processed_1pct.json` selects 16 complete
episodes from distinct objects (0.97% of the hosted episode count, 6.54 GiB).
It is intended only for pipeline flushing, not evaluation.

Prepare the hosted processed archives before constructing the Deform360
adapter. This extracts only the aligned videos/timestamps required by the
loader, converts COLMAP world-to-camera poses to metric camera-to-world poses,
and slices the point/robot trajectories to the exact hosted frame window:

```bash
python scripts/data/prepare_deform360_processed.py \
  --config configs/joint_training/deform360_processed_1pct.json \
  --source /path/to/deform360_processed_1pct \
  --output /path/to/deform360_prepared_1pct \
  --trusted-legacy-robot-pickle
```

The trust flag is required because the pinned public release stores robot state
in legacy pickle-backed `robot.npy` files. Prepared robot state and trajectory
targets are written as pickle-free NPZ files. Configure `Deform360Dataset` with
`rollout_filename="rollout.npz"` for these episodes.

```python
deform360 = Deform360Dataset.from_prepared_root(
    "/path/to/deform360_prepared_1pct",
    rollout_filename="rollout.npz",
)
```

Run one real batch from all three sources after preparation:

```bash
python scripts/data/smoke_unified_dataloader.py \
  --physassets-list /path/to/physassets-scenes.txt \
  --empm-root /path/to/empm/extracted \
  --deform360-root /path/to/deform360_prepared_1pct \
  --num-workers 2
```

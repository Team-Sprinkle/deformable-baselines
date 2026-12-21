# PhysGM reproduction

The official source is pinned as the root-level `PhysGM/` submodule. The first
target is the released cake example with the public PhysGM checkpoint; no
PhysAssets training data is required for this inference check.

The compatibility image derives from the verified CUDA 12.8 PhysGaussian image
and keeps PyTorch 2.7.1 while adding PhysGM's inference dependencies.

```bash
docker build -t deformable-physgm:cu128 -f docker/physgm/Dockerfile docker/physgm
bash scripts/physgm/run_example.sh
bash scripts/physgm/run_simulation.sh
bash scripts/physgm/run_smoke_simulation.sh
```

The released checkpoint belongs at `PhysGM/checkpoints/checkpoint.pt` and is
ignored by the upstream PhysGM repository.

`run_example.sh` creates a disposable source copy under `outputs/physgm/`,
applies `turing-offline.patch`, and runs the released cake example. The patch
uses the DINOv3-L/16 tensors already embedded in the checkpoint and allows
xFormers to select its Turing-compatible attention kernel. The pinned upstream
submodule remains unchanged.

The full released simulation configuration performs internal particle filling
over all predicted Gaussians and can be very slow on an 8 GB Turing GPU. The
bounded smoke script uniformly samples 50,000 valid-opacity Gaussians, disables
particle filling, and renders 50 frames over two simulated seconds to verify the MPM-to-rendering
path without claiming paper-level performance.

## A10G training smoke test

The single-GPU training path starts from the released checkpoint and verifies a
real image-loss forward, backward, optimizer step, metrics write, and checkpoint
save on an A10G. It uses the released cake views only as a smoke fixture; the
placeholder `physical.json` is ignored because all physical losses are disabled.

```bash
docker build -t deformable-physgm:a10 \
  -f docker/physgm/Dockerfile.a10 docker/physgm

PHYSGM_GPU=0 bash scripts/physgm/run_training_smoke.sh
```

The smoke config uses 256px images, batch size 1, BF16, and trains the Gaussian
and physics heads while freezing the backbone and Transformer. For real
fine-tuning, pass a PhysAssets-compatible data-list path to
`scripts/physgm/train_a10.py --data-list ...`; do not use the smoke physical
fixture as a scientific label. Head-only runs save a compact trainable-delta
checkpoint that is loaded on top of the released base checkpoint.

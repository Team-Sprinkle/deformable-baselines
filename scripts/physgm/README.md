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

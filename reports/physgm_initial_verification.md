# PhysGM initial checkpoint verification

Date: 2026-12-05 (America/Los_Angeles). Official source: `PhysGM/` commit
`7722175ba55db54fd430a7d29a4407b8f8ffe6b6`. The test host exposed two NVIDIA
Quadro RTX 4000 GPUs (8 GB, SM 7.5); GPU 1 was used because GPU 0 was occupied.

## Released checkpoint

The public PhysGM checkpoint was downloaded from the authors' Hugging Face
model repository to the upstream-ignored path
`PhysGM/checkpoints/checkpoint.pt`.

- Size: 2,552,652,818 bytes.
- SHA-256: `b4cdf3418d95f497ea2d7ef30cf8783849c9791142304749d7bdf16af5b80b6e`.
- The checkpoint contains the complete PhysGM state, including 415 DINOv3-L/16
  tensors. Loading with `strict=False` produced no missing or unexpected keys.

The model repository labels the checkpoint CC-BY-NC-4.0. The official PhysGM
GitHub repository does not contain a top-level license file, and the embedded
DINOv3 backbone has its own DINOv3 license. Treat this verification as research
use; resolve all applicable licenses before redistribution or commercial use.

## Compatibility environment

The official instructions use PyTorch 2.3.0 with CUDA 12.1. The verified local
image `deformable-physgm:cu128` derives from the existing CUDA 12.8
PhysGaussian environment and uses:

- PyTorch 2.7.1+cu128;
- xFormers 0.0.31;
- gsplat 1.5.3;
- Warp 1.6.2;
- Taichi 1.7.4.

`scripts/physgm/turing-offline.patch` makes three bounded compatibility
changes in a disposable source copy under `outputs/physgm/source`; the pinned
submodule remains unmodified:

1. construct the exact DINOv3-L/16 architecture offline and load its tensors
   from the released PhysGM checkpoint, avoiding a second download from the
   gated DINOv3 repository;
2. allow xFormers to select its Turing-compatible CUTLASS attention operator,
   because the upstream forced FlashAttention-2 operator rejects SM 7.5;
3. composite the white background after packed gsplat rendering, avoiding a
   gsplat 1.5.3 packed-background shape incompatibility.

## Released cake inference

Run:

```bash
PHYSGM_GPU=1 bash scripts/physgm/run_example.sh
```

Result: **PASS**.

| Measurement | Result |
| --- | --- |
| Model forward time | 1.354 seconds after caches were warm |
| Peak PyTorch CUDA allocation | 4,659,365,888 bytes |
| Predicted material | Plasticine |
| Predicted Young's modulus | 475,482.59 |
| Predicted Poisson ratio | 0.4762 |
| Output Gaussians | 237,526 vertices |
| Output PLY | `outputs/physgm/results/cake/point_clouds.ply` |
| Input montage | `outputs/physgm/results/cake/input_images.png` |
| GT/render montage | `outputs/physgm/results/cake/target_renderings.png` |

The four rendered views are visually coherent with the released cake inputs.
This verifies checkpoint loading, DINOv3 feature extraction, the PhysGM
Transformer and prediction heads, gsplat rendering, physical-property decoding,
and PLY export. It does not establish the paper's dataset-level reconstruction
or physics metrics.

## MPM rollout

The full released `down_template.json` was attempted with all 237,526 predicted
Gaussians. Its internal Taichi particle-filling kernel remained at 100% GPU
utilization for roughly ten minutes without completing the first filling stage,
so that run was stopped to avoid an unbounded test on the 8 GB Turing GPU.

A bounded execution test was then run:

```bash
PHYSGM_GPU=1 bash scripts/physgm/run_smoke_simulation.sh
```

Result: **PASS**. The smoke test uniformly samples 50,000 valid-opacity
Gaussians, disables internal particle filling, uses a 50-cell MPM grid, and
renders 50 frames over two simulated seconds. Warp initialized all 50,000 particles, completed the
MPM rollout, rendered every frame, and produced:

- `outputs/physgm/results/cake_smoke/simulation/0000.png` through `0049.png`;
- `outputs/physgm/results/cake_smoke/simulation/output.mp4`.

The smoke output preserves the cake's main appearance but is intentionally a
subsampled engineering check. Between frames 0 and 49, 18,459 of 640,000 pixels
(2.88%) changed by more than two intensity levels; the cake visibly drops and
compresses toward the support surface. It is not the official full-quality
simulation and must not be used as a paper reproduction claim.

## Remaining work

1. Run the full released particle-filling and 50-frame simulation on a faster
   GPU or profile/optimize the Taichi density kernel without changing semantics.
2. Download a bounded PhysAssets evaluation subset with ground-truth physical
   properties and reproduce reconstruction and parameter-prediction metrics.
3. Verify the authors' DPO/training release separately; this checkpoint test
   exercises inference only.
4. Clarify the official source-code license and combined checkpoint/DINOv3
   redistribution terms.

**Overall: PARTIAL MODEL EXECUTION.** The released checkpoint performs a real
example forward pass and a bounded MPM-to-rendering rollout. Full simulation,
dataset evaluation, training, and paper metrics remain unverified.

# Deformable baseline reproduction status

This workspace verifies PhysTwin, EMPM, and SoMA on an NVIDIA RTX 5060 Ti (`sm_120`) in separate CUDA 12.8 Docker images, and checks Deform360's core data pipeline. Project packages were not installed into host Python. Results below distinguish released-output checks and bounded execution tests from independently reproduced paper results.

## Clean checkout

Use a Linux host with Docker, NVIDIA Container Toolkit, and a CUDA-capable NVIDIA GPU. Clone the pinned project and dependency sources before building:

```bash
git clone --recurse-submodules https://github.com/Team-Sprinkle/deformable-baselines.git
cd deformable-baselines
git submodule update --init --recursive
```

The four commands under **Reproduce the verified checks** are the test entrypoints. PhysTwin downloads its released inputs with `--fetch --build`; EMPM builds missing images automatically and runs synthetic checks because its official sample is unavailable; Deform360 downloads its selected sample. SoMA needs its [public sample](scripts/soma/README.md) extracted before running its script. Runtime data, logs, and outputs are kept outside Git.

## Progress and remaining tasks

| Project | Reproduced or verified | Status | Remaining for full paper verification |
| --- | --- | --- | --- |
| [PhysTwin](reports/phystwin_remaining_verification.md) | Released 22-scene 3D Chamfer/tracking and official 2D PSNR, SSIM, LPIPS, and IoU reproduce the paper's rounded Table 1 values. A released rope checkpoint completed a 50-frame GPU rollout. One bounded CMA generation, one gradient epoch, and two Gaussian training iterations ran on processed rope data. | **Partial paper reproduction:** released-output metrics pass; training checks do not establish convergence. | [Remaining tasks](scripts/phystwin/README.md) |
| [EMPM](reports/empm_followup.md) | CUDA 12.8 Warp MPM ran two steps with 27 synthetic particles. Gaussian rasterization, `simple-knn`, PyTorch3D Chamfer/backward, and the official trainer import passed in the follow-up image. | **Partial environment verification:** no official experiment or paper metric reproduced. | [Remaining tasks](scripts/empm/README.md) |
| [SoMA](reports/soma_followup.md) | Public sample data loaded. CUDA MMCV, DGL, PyTorch3D, Gaussian rasterization, and `simple-knn` ran. Both model stages initialized; stage 1 completed a real-sample forward pass and one optimizer update. | **Partial model execution:** bounded untrained step passes; no trained rollout or paper metric reproduced. | [Remaining tasks](scripts/soma/README.md) |
| [Deform360](reports/deform360_reproduction.md) | Public sample preprocessing and core tests pass. | **Partial pipeline reproduction:** GPU annotation and world-model stages remain unverified. | [Remaining tasks](scripts/deform360/README.md) |

The [PhysTwin paper verification record](reports/phystwin_full_paper_verification.md) covers the 3D and rope checks; the [remaining-verification report](reports/phystwin_remaining_verification.md) records the completed 22-scene 2D table and current blockers. The EMPM and SoMA links above are their final verification reports. [Deform360's bounded reproduction report](reports/deform360_reproduction.md) records its separate core-pipeline results and remaining blockers.

## Reproduce the verified checks

Run from this workspace root. GPU-heavy scripts use `/tmp/deformable-baselines-gpu.lock` to avoid contention.

| Project | Command | What it replays |
| --- | --- | --- |
| PhysTwin | `bash scripts/phystwin/reproduce.sh` | Released rope rollout, 22-scene 3D and 2D metrics, input checksums, raw point-cloud diagnostic, and bounded training stages. On a clean workspace, add `--fetch --build`. |
| EMPM | `bash scripts/empm/reproduce.sh` | Synthetic MPM step, CUDA extensions, PyTorch3D Chamfer/backward, and trainer import. Missing images build automatically. |
| SoMA | `bash scripts/soma/reproduce.sh` | Builds the self-contained SoMA image, then checks dependencies, model initialization, a real-sample forward pass, and one optimizer update. The public sample must be extracted first; add `--with-pytorch3d` for the optional probe. |
| Deform360 | `bash scripts/deform360/reproduce.sh` | Downloads the selected sample, runs camera, tactile, and robot processing, checks the outputs, and runs the core tests. |

The official [PhysTwin dataset](https://huggingface.co/datasets/Jianghanxiao/PhysTwin/tree/main) was fetched selectively with HTTP byte ranges. The SoMA public sample is recorded in its follow-up report. The EMPM official sample remains unavailable through the inspected project sources.

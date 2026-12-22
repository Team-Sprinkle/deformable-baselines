# Deformable baseline reproduction status

This workspace verifies PhysTwin, EMPM, and SoMA on an NVIDIA RTX 5060 Ti (`sm_120`) in separate CUDA 12.8 Docker images, and checks Deform360's core data pipeline. Project packages were not installed into host Python. Results below distinguish released-output checks and bounded execution tests from independently reproduced paper results.

## PhysGM + EMPM unified data interface

Section 4.1 development uses PhysGM as the backbone and normalizes PhysAssets,
EMPM, and aligned Deform360 episodes through the adapters in
[`joint_training/data/`](joint_training/data/README.md). Every adapter preserves
the flat PhysGM image/camera inputs and adds explicit metric transforms,
optional trajectory/depth/tactile blocks, and loss-validity flags. Mixed-source
training uses homogeneous batches so variable-length dynamic targets are never
silently padded or mixed with static PhysAssets samples.

The modular Hydra entrypoint follows the same Compose API pattern as
`self_play_drone`:

```bash
python -m joint_training.main --cfg
bash scripts/joint_training/run_hydra_train.sh trainer.config.max_steps=10
```

Dataset, loader, backend, simulator, renderer, loss, model wrapper, optimizer,
and trainer are independently selected through config groups under
`configs/joint_training/hydra/`.

The repository also contains two Blender-based synthetic-data curation pipelines. Everything required to construct the procedural example scenes is versioned here; generated images, videos, depth maps, and models are deliberately excluded from Git.

## Synthetic data curation

There are two different datasets. Do not treat them as interchangeable physics ground truth.

| Dataset | Purpose | Physics during curation | Main scripts | Default output |
| --- | --- | --- | --- | --- |
| PhysGaussian static sponge | Train a static 3D Gaussian model before applying PhysGaussian's Warp MPM | No deformation: Blender renders a fixed procedural mesh | [`scripts/static_data/`](scripts/static_data/README.md), [`scripts/physgaussian/run_sponge.sh`](scripts/physgaussian/run_sponge.sh) | `generated_data/physgaussian/sponge/` |
| EMPM-style deformable cloth | Exercise EMPM/PhysTwin RGB-D ingestion, masks, tracking, calibration, and action-conditioned deformation | Blender Cloth, not MPM | [`scripts/synthetic_data/`](scripts/synthetic_data/README.md) | `generated_data/empm/cloth_push_001/` |

The checked-in [`scripts/curate_synthetic_data.sh`](scripts/curate_synthetic_data.sh) is the common entrypoint. It builds the Docker environments, creates the procedural source asset, renders the datasets, encodes the dynamic videos, and runs both validators.

### 1. Prerequisites

Run from the repository root on Linux with Docker installed. The Blender curation step is CPU-only and does not require host Python packages or an NVIDIA GPU. Initialize the pinned PhysGaussian source only when proceeding to 3DGS training and MPM simulation:

```bash
git submodule update --init --recursive PhysGaussian
```

### 2. Fast end-to-end check

This creates a 4/2-view static dataset and a 12-frame, three-camera dynamic sequence:

```bash
bash scripts/curate_synthetic_data.sh --all --smoke
```

Smoke outputs use separate names (`sponge_smoke` and `cloth_push_smoke`), so they do not block or overwrite the production datasets.

Completed, validated outputs are skipped on subsequent runs. To regenerate them deterministically with the same seed:

```bash
bash scripts/curate_synthetic_data.sh --all --smoke --overwrite
```

### 3. Production curation

The default production settings are 120 training plus 24 test views at 800×800 for the static object, and 90 frames at 640×480 and 30 FPS from three cameras for the dynamic object.

```bash
# Both datasets
bash scripts/curate_synthetic_data.sh --all

# Or curate only one side
bash scripts/curate_synthetic_data.sh --static
bash scripts/curate_synthetic_data.sh --dynamic
```

To keep generated data outside the checkout, set an absolute output root:

```bash
CURATION_OUTPUT_ROOT=/absolute/path/to/deformable-data \
  bash scripts/curate_synthetic_data.sh --all
```

The curation sources and contracts are:

- [`scripts/static_data/generate_example_assets.py`](scripts/static_data/generate_example_assets.py): creates the license-free procedural sponge `.blend` asset.
- [`scripts/static_data/render_blender.py`](scripts/static_data/render_blender.py): imports, normalizes, lights, and renders the static object.
- [`scripts/static_data/build_dataset.py`](scripts/static_data/build_dataset.py): launches Blender and validates the NeRF/3DGS dataset.
- [`scripts/synthetic_data/render_blender.py`](scripts/synthetic_data/render_blender.py): constructs the cloth, controller, three calibrated cameras, Blender Cloth simulation, RGB/depth/mask passes, actions, and vertex ground truth.
- [`scripts/synthetic_data/build_dataset.py`](scripts/synthetic_data/build_dataset.py): launches Blender, encodes MP4 videos, and validates the EMPM-style dataset.
- [`configs/physgaussian/sponge_compression.json`](configs/physgaussian/sponge_compression.json): material, grid, boundary condition, and camera settings for the later PhysGaussian MPM rollout.

Every completed dataset contains `metadata.json` and `validation_report.json`. The static validator checks split counts, transforms, passes, and unique cameras. The dynamic validator checks all three RGB-D streams, exact object/controller masks, calibration conventions, depth range, actions, and physical motion.

### 4. Use the curated data

For PhysGaussian, train the static 3DGS and run the checked-in compression-and-release MPM configuration:

```bash
bash scripts/physgaussian/run_sponge.sh
```

If the default static dataset is absent, this command creates it first. Set `SPONGE_DATA_DIR=/absolute/path/to/static/dataset` to use another compatible dataset. The expected and produced paths are documented in [`scripts/physgaussian/README.md`](scripts/physgaussian/README.md).

For EMPM/PhysTwin, use `generated_data/empm/cloth_push_001` as one case directory under the upstream `data/different_types` convention. Exact masks already exist, so segmentation must be skipped rather than overwriting them. Details of the calibration, action, RGB-D, mask, and ground-truth files are in [`scripts/synthetic_data/README.md`](scripts/synthetic_data/README.md).

Important limitation: the dynamic example is rendered in the EMPM input format, but its deformation comes from Blender Cloth. It has no ground-truth MPM Young's modulus, Poisson ratio, density, or yield stress. It is valid for pipeline development and synthetic observation experiments, not for claiming MPM parameter-recovery accuracy.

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
| [PhysGM](reports/physgm_initial_verification.md) | The released checkpoint completed the cake example forward pass, predicted 237,526 Gaussians plus `E`, `ν`, and material, and produced coherent renders. A bounded 50k-Gaussian, five-frame Warp MPM rollout rendered successfully. | **Partial model execution:** released checkpoint inference and bounded simulation pass; full particle filling, dataset metrics, and training remain unverified. | [Remaining tasks](scripts/physgm/README.md) |
| [SoMA](reports/soma_followup.md) | Public sample data loaded. CUDA MMCV, DGL, PyTorch3D, Gaussian rasterization, and `simple-knn` ran. Both model stages initialized; stage 1 completed a real-sample forward pass and one optimizer update. | **Partial model execution:** bounded untrained step passes; no trained rollout or paper metric reproduced. | [Remaining tasks](scripts/soma/README.md) |
| [Deform360](reports/deform360_reproduction.md) | Public sample preprocessing and core tests pass. | **Partial pipeline reproduction:** GPU annotation and world-model stages remain unverified. | [Remaining tasks](scripts/deform360/README.md) |

The [PhysTwin paper verification record](reports/phystwin_full_paper_verification.md) covers the 3D and rope checks; the [remaining-verification report](reports/phystwin_remaining_verification.md) records the completed 22-scene 2D table and current blockers. The EMPM and SoMA links above are their final verification reports. [Deform360's bounded reproduction report](reports/deform360_reproduction.md) records its separate core-pipeline results and remaining blockers.

## Reproduce the verified checks

Run from this workspace root. GPU-heavy scripts use `/tmp/deformable-baselines-gpu.lock` to avoid contention.

| Project | Command | What it replays |
| --- | --- | --- |
| PhysTwin | `bash scripts/phystwin/reproduce.sh` | Released rope rollout, 22-scene 3D and 2D metrics, input checksums, raw point-cloud diagnostic, and bounded training stages. On a clean workspace, add `--fetch --build`. |
| EMPM | `bash scripts/empm/reproduce.sh` | Synthetic MPM step, CUDA extensions, PyTorch3D Chamfer/backward, and trainer import. Missing images build automatically. |
| PhysGM | `PHYSGM_GPU=1 bash scripts/physgm/run_example.sh` | Released cake checkpoint inference, physical-property prediction, Gaussian rendering, and PLY export. Run `run_smoke_simulation.sh` afterward for the bounded MPM rollout. |
| SoMA | `bash scripts/soma/reproduce.sh` | Builds the self-contained SoMA image, then checks dependencies, model initialization, a real-sample forward pass, and one optimizer update. The public sample must be extracted first; add `--with-pytorch3d` for the optional probe. |
| Deform360 | `bash scripts/deform360/reproduce.sh` | Downloads the selected sample, runs camera, tactile, and robot processing, checks the outputs, and runs the core tests. |

The official [PhysTwin dataset](https://huggingface.co/datasets/Jianghanxiao/PhysTwin/tree/main) was fetched selectively with HTTP byte ranges. The SoMA public sample is recorded in its follow-up report. The EMPM official sample remains unavailable through the inspected project sources.

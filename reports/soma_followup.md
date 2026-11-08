# SoMA Blackwell follow-up

Date: 2026-11-07 (America/Los_Angeles). SoMA source: `8e8772a98f5eeb332745d9b6dd008e6927f050af`. GPU: RTX 5060 Ti 16 GB (`sm_120`), driver 580.178.04. Consolidated image: `deformable-soma:repro-cu128` (`sha256:39ce3ebd18ca79411f301f741569e88fc107e0b42b718c69d43a0a9e864ad54e`), based on the CUDA 12.8 development image. Python 3.10, PyTorch `2.8.0+cu128`, `torch.version.cuda == 12.8`, CUDA compiler 12.8.93, PyTorch C++ ABI `_GLIBCXX_USE_CXX11_ABI=True`.

## Result

| Item | Status | Measured evidence |
|---|---|---|
| PyTorch GPU | PASS | RTX 5060 Ti `sm_120`; real-sample model forward and optimizer step below confirm GPU execution |
| MMCV 1.x `runner` / `cnn` / `ops` | PASS | `mmcv-full==1.7.2` built with CUDA; furthest-point sampling, grouping, neighborhood query, three-NN, KNN executed on GPU; `logs/soma_mmcv_ops.log` |
| DGL graph execution | PASS | `dgl==2.4.0` built from source for CUDA 12.8 / `sm_120`; GPU graph transfer and `update_all` message passing returned `[[4,5],[0,1],[2,3]]`; `logs/soma_dgl_source_ops.log` |
| PyTorch3D | PASS | Local source `e4ad6e5687a360ccdc6ebd91348e8dbbac97bf31` built as `pytorch3d==0.7.9` for `sm_120`; GPU KNN and backward passed; `logs/soma_pytorch3d_ops.log` |
| `diff-gaussian-rasterization` | PASS | Existing CUDA 12.8/sm_120 build rasterized one Gaussian and completed backward; 16×16 image, sum 17.6593; `logs/soma_existing_extensions.log` |
| `simple-knn` | PASS | Existing CUDA 12.8/sm_120 build computed four finite GPU distances, each 1.3333334; same log |
| Sample data | PASS | 228,512,780-byte public archive; 296 MB extracted, `scene_info.json`, point cloud, images; SHA256 `91a1e961cf4b45e776b8c1995ce2452515bf29da621ec20a10430cc6dce77ce1` |
| Stage 1 cache | PASS | 15 `pred_stage1/frame_{0,10,...,140}.pth` files in archive, loaded by stage 2 constructor |
| Bounded sample batch | PASS | One real scene, one camera, two label frames; dataset length 1, image tensor `[1,3,960,540]`, label `[1,2,3,480,640]`, controller `[1,2,30,3]`; `logs/soma_sample_batch_dgl24.log` |
| Stage 1 / stage 2 checkpoints | BLOCKED | Neither model checkpoint is in archive or source checkout; official README names paths but gives no download link; project website has no checkpoint link |
| Model import | PASS | `mmgs.models` imported with pinned Gaussian Python source and explicit compatibility overlays; `logs/soma_final_import.log` |
| Stage 1 model initialization | PASS | Actual sample PLY; `GsSimulatorEmbodied`, 2,471,920 parameters, GPU peak allocated 10.1 MiB; `logs/soma_model_init_stage1_final.log` |
| Stage 2 model initialization | PASS | Actual sample PLY and 15 cache entries; `GsSimulatorEmbodiedS2`, 2,471,920 parameters, GPU peak allocated 18.5 MiB; `logs/soma_model_init_stage2_final.log` |
| Stage 1 forward pass | PASS | Real sample, bounded to one scene/camera/two frames; finite render and dynamics losses, GPU peak allocated 3753.8 MiB; `logs/soma_forward.log` |
| Stage 1 optimizer iteration | PASS | Same bounded sample; loss 39848.49082381863, backward completed, one parameter changed by 0.00039999998989515007 after `optimizer.step()`, GPU peak allocated 3754.2 MiB; `logs/soma_train_step.log` |
| Rollout | BLOCKED | Trained model checkpoint unavailable. No rollout claimed. |

## Dependency path and changes

SoMA directly imports MMCV 1.x `mmcv.runner`, `mmcv.cnn`, `mmcv.parallel`, and point-cloud `mmcv.ops`; MMCV 2.x is not an API-compatible replacement. The `mmcv-builder` stage in `docker/soma/Dockerfile` builds the unmodified PyPI `mmcv-full==1.7.2` source snapshot (original archive SHA256 `aa276a2c68fa84db9bbcdcf6ae941e30f0cb4a7f175bd283516669e00bab3759`) against PyTorch 2.8/CUDA 12.8 with `MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4`. An earlier build without `FORCE_CUDA=1` created a CPU-only extension: `furthest_point_sampling_forward_impl: implementation for device cuda:0 not found`. The corrected build produced `sm_120` CUDA kernels and passed the operations listed above. No MMCV source edits were needed. Consolidated build output is in `logs/soma_multistage_build.log`.

The Gaussian rasterizer and simple-knn were inherited from the existing CUDA 12.8 development base. Their installed `direct_url.json` files identify `/opt/diff-gaussian-rasterization` and `/opt/simple-knn`; `cuobjdump --list-elf` found `sm_120.cubin` objects in both. They were executed here, not merely imported. See `scripts/soma/check_existing_extensions.py` and its log.

The local PyTorch3D source at `vendor/pytorch3d` was checked for CUB and build flags, then built by the optional `pytorch3d-probe` target in `docker/soma/Dockerfile`. It built against the same PyTorch 2.8/CUDA 12.8 ABI with `FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4`; `cuobjdump` found native `sm_120` cubins. `pytorch3d.ops.knn_points` returned squared distances `[[0, 4], [1, 1]]` on CUDA, and backward produced finite gradients (`logs/soma_multistage_probe_reproduce.log`). SoMA's live `mmgs`/`tools` code has no active PyTorch3D import (one transform import is commented), so this is a separate dependency check.

The DGL 2.1.0 PyPI wheel plus `torchdata==0.7.1` first failed import because it tries to load `libgraphbolt_pytorch_2.8.0.so`, which the package does not ship (`logs/soma_dgl_import.log`). A graph GPU test with that wheel then failed because it was CPU-only (`logs/soma_dgl_gpu_final.log`). The official [DGL 2.1 release notes](https://github.com/dmlc/dgl/releases/tag/v2.1.0) list PyTorch through 2.2 and CUDA through 12.1; even the newer [DGL releases](https://github.com/dmlc/dgl/releases) do not establish this exact ABI combination. The publisher's wheel index at `data.dgl.ai` was unreachable from this host (`SSL_ERROR_SYSCALL`), so no CUDA wheel was tested. The consolidated image uses the source build below and has no installed DGL patch.

The targeted replacement uses DGL tag `v2.4.0` at commit `c6c874bf7ea085beb04ea1487cfd216a0bacd6c1`, with nine core submodules pinned by that repository. The `dgl-builder` stage in `docker/soma/Dockerfile` builds only the core CUDA library with `-DUSE_CUDA=ON -DCUDA_ARCH_NAME=Manual -DCUDA_ARCH_BIN=120 -DCUDA_ARCH_PTX=120 -DBUILD_GRAPHBOLT=OFF -DBUILD_SPARSE=OFF -DBUILD_TORCH=OFF -DBUILD_CPP_TEST=OFF -DUSE_LIBXSMM=OFF`. Its CMake log confirms `-gencode arch=compute_120,code=sm_120` and PTX `compute_120`; `cuobjdump` found native `sm_120` cubins in `libdgl.so`. The installed package reports `dgl==2.4.0`; a real graph GPU transfer and `update_all(copy_u, sum)` passed (`logs/soma_multistage_reproduce.log`). No DGL source patch was needed.

SoMA's `mmgs/models/utils/pooling.py` starts with an unused `from turtle import forward`, which triggers a missing Tkinter import in the headless container. `docker/soma/compat/pooling.py` is a copy with only that line removed. The upstream SoMA checkout was not edited. SoMA also expects the Graphdeco Python package under `gaussian-splatting/`; `docker/soma/gaussian-python/` contains only the necessary Python files and license from upstream commit `54c035f7834b564019656c3e3fcc3646292f727d`. The bundled preprocessing Gaussian source is not interchangeable: its `scene` package uses relative imports that fail when SoMA imports `scene.gaussian_model` as a top-level module. The real sample PLY has a single isotropic `scale_0`, while the upstream Graphdeco helper expects three scale coordinates and first raised `IndexError: index 1 is out of bounds for dimension 1 with size 1`. The compatibility copy `docker/soma/compat/gaussian_model.py` repeats that one scale across the three axes in `get_scaling` and otherwise copies the pinned Graphdeco file. The Dockerfile copies both compatibility files into the image. This matches SoMA's own preprocessing treatment of isotropic scales; it does not edit the research model.

`python3.10 -m pip check` reports `decord 0.6.0 is not supported on this platform`: that available wheel advertises a CPython 3.6 tag despite importing under Python 3.10. The bounded real sample decoded successfully, so the warning did not block this run.

## Data and checkpoints

The [official README](https://github.com/Wrioste/SoMA#data) links the sample archive. A HEAD request returned `Content-Length: 228512780`, below the 5 GB approval threshold. The archive was downloaded to `data/soma/soma_data_sample.tar.gz` and extracted under `data/soma/soma_data_sample/`. Both cloth-lift configs now load using the real `gravity_rot_quat` in `scene_info.json` (`logs/soma_config.log`). The stage 2 constructor loaded all 15 stage 1 cache files.

No `epoch_15.pth` stage 1 model checkpoint or `epoch_25.pth` stage 2 model checkpoint was found in the archive or source checkout. The [README usage commands](https://github.com/Wrioste/SoMA#usage) mention those paths without download links, and the [project page](https://city-super.github.io/SoMA/) has no checkpoint link. This is an availability finding for the inspected official sources, not proof that checkpoints have never been released elsewhere. The cached `frame_*.pth` files are intermediate Gaussian states, not trained model weights.

## Bounded model execution

`scripts/soma/check_forward.py` and `scripts/soma/check_train_step.py` load the actual `left_lift_1` sample and stage 1 config. They bound `split_list` to frames 0–20, `max_frame=2`, `max_cam_num=1`, `max_cam_total=1`, and rollout steps to 1. The forward returned finite dynamics and render terms, including L2 render loss 3549.0872, SSIM render loss 4148.4644, and PSNR 23.6865 (`logs/soma_forward.log`). The training check used MMCV's `MMDataParallel`, SoMA's `train_step`, PyTorch backward, and one configured optimizer step; its finite loss was 39848.4908 and a trainable parameter changed by 0.0004 (`logs/soma_train_step.log`). Both ran on `sm_120`; peak allocated GPU memory was approximately 3.75 GiB. These validate an untrained model's first step, not a trained rollout or scientific quality.

## Exact reproduction

From the workspace root:

```bash
bash scripts/soma/reproduce.sh
# Optional separate dependency probe:
bash scripts/soma/reproduce.sh --with-pytorch3d
```

The script builds `deformable-empm:dev-cu128` and `deformable-soma:repro-cu128` if missing. The single multi-stage SoMA Dockerfile builds pinned MMCV and DGL CUDA wheels in builder stages, then copies only wheels and the pinned SoMA/Gaussian Python sources into the runtime image. The source build trees are absent from the runtime image. Only the public sample and check scripts are mounted at runtime. The default run checks both configs, model import, a bounded sample batch, Gaussian/MMCV/DGL operations, both model initializations, the real-sample forward, and the optimizer step. GPU checks use `/tmp/deformable-baselines-gpu.lock`; forward and optimizer checks each have a 180-second timeout. `--with-pytorch3d` builds the optional `pytorch3d-probe` target from the same Dockerfile and verifies GPU KNN/backward.

The consolidated build completed successfully (`logs/soma_multistage_build.log`), producing an 18.6 GB runtime image. The default command exited 0 (`logs/soma_multistage_reproduce.log`): DGL GPU message sums were `[[4,5],[0,1],[2,3]]`, stage 1 and 2 initialized, a bounded real-sample forward returned finite losses, and one optimizer step changed a parameter by about 0.0004. The optional target also built and passed GPU KNN/backward (`logs/soma_pytorch3d_probe_build.log`, `logs/soma_multistage_probe_reproduce.log`). Individual render losses vary because the model is initialized without a trained checkpoint. No host Python, driver, CUDA, or upstream research checkout files were changed.

A trained checkpoint remains a separate prerequisite for a rollout.

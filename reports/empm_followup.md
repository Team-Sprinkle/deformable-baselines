# EMPM follow-up: official sample access and GPU verification

Date: 2026-11-07 (America/Los_Angeles). Source: `empm/` commit `8e241057ca9ec6ad19c3fb7d75dc7407baba8de0`. PyTorch3D source: `vendor/pytorch3d/` commit `e4ad6e5687a360ccdc6ebd91348e8dbbac97bf31`. Host GPU: RTX 5060 Ti, SM 12.0. The measured checks below supersede the initial environment smoke report.

## Official sample availability

**BLOCKED: no verified public EMPM sample archive or access path was found.** The [official README](https://github.com/rai-opensource/empm#data-preparation) has `download them [here]()` with an empty link. [Issue #1](https://github.com/rai-opensource/empm/issues/1), opened 2026-10-01, asks for the URL and remains open with no answer shown. [Releases](https://github.com/rai-opensource/empm/releases) has no releases. The [project page](https://embodied-mpm.github.io/), [RAI paper page](https://rai-inst.com/resources/papers/empm-embodied-mpm-for-modeling-and-simulation-ofdeformable-objects/), and [arXiv paper](https://arxiv.org/abs/2601.17251) link to the paper/project/code but provide no dataset or supplement archive. Exact-name searches for `double_lift_sloth_test` and EMPM on public hosting found no usable sample. A connected Google Drive search was attempted for `EMPM`, `double_lift_sloth`, and `Embodied MPM`, but the connector returned `Unknown tool`; this source could not be checked. `data/empm/` is empty. A local file search found no EMPM sample directory or matching calibration set.

Archive size, checksum, dataset license, and permission to redistribute **cannot be verified** without an archive. The code's RAI Research License and Inria Gaussian Splatting restrictions in `empm/README.md` are code licenses, not proof of a dataset license.

The sample config selects `double_lift_sloth_test` under `./data_custom/ours/data/different_types/`. `test_empm.py` reads `calibrate.pkl`, `metadata.json` (`intrinsics` and `WH`), and `final_data.pkl`; `train_empm.py` also needs `split.json`. Preprocessing expects three depth camera directories, color videos, masks, calibration, and checkpoint-backed segmentation/tracking. `RealData` expects `object_points`, `object_colors`, `object_visibilities`, `object_motions_valid`, `controller_points`, `surface_points`, and `interior_points` in `final_data.pkl`. The local PhysTwin `double_lift_sloth` directory has `final_data.pkl` and `split.json` but lacks `calibrate.pkl` and `metadata.json`; its case name and provenance also differ. It was not used as EMPM data.

## Environment work and measured checks

New image: `deformable-empm:followup-cu128`, ID `sha256:d8401442b7c5aa8d0061e1adda63a8034c10f914228a0a96a8abc8d93be70f61` (21,042,486,395 bytes reported by Docker). Built by `docker/empm/Dockerfile.followup` from `deformable-empm:pipeline-cu128` without changing the parent tag. It adds `libglu1-mesa` to resolve the observed pyrender/pyglet `GLU` import failure, and builds pinned local PyTorch3D 0.7.9 with CUDA for `sm_120`. `pip check` passed. Build log: `logs/empm_followup_build.log`.

| Check | Result | Evidence |
|---|---|---|
| PyTorch 2.8.0+cu128 on RTX 5060 Ti | PASS | `logs/empm_followup_check.log` |
| PyTorch3D CUDA Chamfer distance and backward | PASS | Loss 0.0600000061; finite gradient, same log |
| Official trainer import | PASS with `PYNPUT_BACKEND=dummy` for headless container | `logs/empm_followup_trainer_import_dummy.log` |
| `simple-knn` CUDA and Gaussian rasterizer | PASS | finite distances, finite nonzero 16×16 RGB render, radius 4; `logs/empm_followup_extensions.log` |
| EMPM Warp MPM physics | PASS | 27 generated particles, two 0.001 s steps, max displacement 2.9414892e-5 m; `logs/empm_followup_mpm.log` |
| Documented `test_empm.py` on sample config | BLOCKED at first data read | `FileNotFoundError: .../double_lift_sloth_test/calibrate.pkl`; `logs/empm_followup_official_test_blocked.log` |
| Documented `process_data.py` import | BLOCKED by missing `sam2` module | `logs/empm_followup_process_blocked.log` |

The synthetic output is `outputs/empm/trajectory.npy` (1,100 bytes), not an official EMPM experiment. The smoke records PyTorch peak allocated memory as 7,680 bytes; this excludes Warp allocations and does not measure total GPU process memory. `PYNPUT_BACKEND=dummy` disables interactive keyboard handling and is appropriate only for unattended tests. An attempted `PYGLET_HEADLESS=1` import failed because EGL is absent; leaving that variable unset allowed the trainer import.

The preprocessing stack is still incomplete: `sam2` and `groundingdino` are absent. `segment_utils.py` requires `sam2.1_hiera_large.pt`, `groundingdino_swint_ogc.pth`, and `GroundingDINO_SwinT_OGC.py` at `data_pipeline/data_process/groundedSAM_checkpoints/`. The setup script downloads the two weights, but does not copy that config file into the required path. `video_track_utils.py` also calls `torch.hub.load` for CoTracker3 at runtime. These are separate environment/model-resource requirements, but installing them now cannot overcome the missing official RGB-D observations. No checkpoints were downloaded and no full optimization was launched. The test method can use default parameters if `best_model_param.pt` is absent; the first hard failure is still the missing calibration file.

## Exact commands

From workspace root, build and reproduce all successful new checks:

```bash
bash scripts/empm/reproduce.sh
```

The consolidated entrypoint ran successfully after refactoring and saved the same four pass logs. It uses the same GPU lock and saves the three pass logs above plus the trainer import log. The two blocked official commands were executed in the follow-up image with the source mounted read-only, 40-second timeout, sample config, and logs named above. The successful script is the reproducible verification entry point; the blocked commands are diagnostic evidence, not successes.

Exact blocked-entrypoint commands (run from workspace root; each exited 1):

```bash
bash -o pipefail -c 'timeout 40 docker run --rm --gpus all --shm-size=2g -e PYTHONPATH=/workspace/empm -e PYNPUT_BACKEND=dummy -v "$PWD/empm:/workspace/empm:ro" -w /workspace/empm deformable-empm:followup-cu128 python3.10 scripts/train_test/test_empm.py --exp_config configs/experiments_sample.yaml 2>&1 | tee logs/empm_followup_official_test_blocked.log'
bash -o pipefail -c 'timeout 40 docker run --rm --gpus all --shm-size=2g -e PYTHONPATH=/workspace/empm -v "$PWD/empm:/workspace/empm:ro" -w /workspace/empm deformable-empm:followup-cu128 python3.10 scripts/data_process/process_data.py --exp_config configs/experiments_sample.yaml 2>&1 | tee logs/empm_followup_process_blocked.log'
```

## Workarounds and next steps

1. Request the archive URL, `double_lift_sloth_test` file manifest, size, checksum, and dataset license from the authors on [issue #1](https://github.com/rai-opensource/empm/issues/1). Confirm any individual download above 5 GB before fetching it.
2. For a method-level test, use the existing isolated physics and Gaussian checks while waiting for the sample. They verify CUDA execution but cannot establish paper-level results.
3. For a custom-data EMPM run, collect synchronized three-camera RGB-D recordings and camera intrinsics/extrinsics, then provide the layout and metadata expected by `process_data.py`. Install Grounded-SAM-2/GroundingDINO and their checkpoints, supply the config at its expected path, and test one short sequence first. This is a custom experiment, not the released sample.
4. A PhysTwin-derived adapter is only a possible exploratory compatibility project after checking field semantics, units, calibration provenance, and licensing. Do not rename or copy its `final_data.pkl` into EMPM and claim official reproduction.

**Overall: PARTIAL.** GPU physics, Gaussian CUDA kernels, PyTorch3D CUDA Chamfer, and the trainer import work in the new image. Official sample processing, training, and rollout remain blocked by unavailable observations; preprocessing also lacks the Grounded-SAM-2 stack and weights.

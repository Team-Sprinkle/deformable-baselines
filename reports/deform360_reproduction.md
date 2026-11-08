# Deform360 bounded reproduction

Date: 2026-11-07 (America/Los_Angeles). Official code: [`lhy0807/deform360`](https://github.com/lhy0807/deform360) at `d8522a4403b766aeb387510c04e89032a56fdf35`, version `0.2.0`. Official raw dataset: [`brownu/deform360`](https://huggingface.co/datasets/brownu/deform360) at `5ea8c5d3fc7b4a7b4f9f921f2ceb1de24610f6a4`. Isolated image: `deformable-deform360:core-py310` (`sha256:2ccf29a627cbddf33910e73837117a1978ed5e2d25eb95e901972f3b507318b7`). No host Python or driver changes.

## Scope and result

The repository releases dataset access and preprocessing, not world-model training code or pretrained world-model checkpoints. This reproduction runs one *official raw recording* through its camera synchronization, tactile alignment, and ArUco robot-pose stages. It is a dataset pipeline check, not a paper model or metric reproduction. The current pinned public raw snapshot has 190 object directories; the paper describes 198 objects. Only one recording from `001-rope` was fetched here.

| Component | Status | Evidence |
|---|---|---|
| Pinned Python environment | PASS | Python 3.10, `deform360==0.2.0`, NumPy 1.26.4, OpenCV contrib 4.10.0.84, Hugging Face Hub 0.36.0, h5py 3.12.1, plyfile 1.1; `pip check` found no broken requirements; `logs/deform360_build.log` |
| Raw sample download | PASS | 20 files, 6,727,487 bytes: two episode-0 MP4/timestamp pairs, four tactile `.npy`/timestamp/median trios, three calibration arrays, metadata; exact sizes checked against the pinned Hub tree; `logs/deform360_fetch.log` |
| Two-camera undistortion and alignment | PASS | 258 synchronized 1280×720 RGB frames per camera, common timeline, calibration and output provenance; maximum camera timing delta 12,239 μs, all 258 within 100,000 μs; `logs/deform360_undistort.log` and `episode_0000/alignment.json` |
| Four-sensor tactile alignment | PASS | Four float32 `(258,16,32)` arrays, all 258 timestamps within 150,000 μs for every sensor; maximum delta across sensors 79,869 μs; `logs/deform360_tactile.log` |
| Robot-pose annotation | PASS | Official CPU `deform360-annotate robot` generated validated monomanual `robot.npz`: actions `(258,5,3)`, transforms `(258,4,4)`, opening range 0.01953–0.16563 m; `logs/deform360_robot.log` |
| Published loaders and provenance | PASS | `MultiViewDataset`, `TactileDataset`, and `load_robot_state` loaded real outputs; checked first, middle, and last camera/tactile frames, finite calibration/robot arrays, common length, and tactile invalid column; `logs/deform360_check_sample.log` |
| Repository core tests | PASS | 43 calibration, timestamp, undistortion, tactile, and dataset tests; `logs/deform360_core_tests.log` |
| Provenance-based resume | PASS | `--no-overwrite` accepted both cameras, all four tactile sensors, and robot output; `logs/deform360_*_resume.log` |
| CUDA annotation stages | NOT TESTED | SAM3, Splatfacto, depth, tracking, and other GPU annotation stages require the optional heavy processing stack and additional model inputs. The verified core pipeline here runs on CPU. |
| World-model training / rollout / paper metrics | BLOCKED | The official code repository explicitly says world-model baselines, training code, and pretrained world-model checkpoints are not released. |

The raw camera clips have SHA256 `58dbff8e83d1b45f09b3904649177127c4f8ad93151fa5e61e116fa607f19c56` (cam0) and `492eb26e7e007424be1254194e2adccf3e2fd2cdcbdaf3b6c9c66ec6546f0702` (cam1). The selected raw subset uses 6.5 MiB on disk; generated processed outputs use about 12 MiB. The episode anchor is `brics-odroid-001_cam0`, with timestamp range 1766067991361901–1766067999925659 μs and timeline SHA256 `e2f11d230883750567ee5a0f95cf8a3a87f152d389c9e5dced39d946bda750a3`.
The generated `robot.npz` has SHA256 `7953c544576a3669d646c6e1e1113c6099ff2e23cc90c1b5e9450db2a9f80a16`.

The two-view robot result establishes that the released annotation stage executes on this sample. It does not establish the accuracy obtained with all calibrated views or against ground truth. Tactile values are normalized responses, not forces.

## Reproduce

From the workspace root:

```bash
bash scripts/deform360/reproduce.sh |& tee logs/deform360_reproduce.log
```

The script checks out the pinned source if absent, builds the separate image if absent, fetches only the 6.7 MB sample with a 50 MB guard, runs the three official processing commands, validates their outputs with official readers, and runs the five relevant test modules. Existing outputs are verified through each command's `--no-overwrite` provenance path. It returns downloaded and generated files to the workspace user because the official robot writer creates its NPZ with mode 0600. The final complete run exited 0; its outputs are in `logs/deform360_reproduce.log`.

The individual official commands used are:

```bash
deform360-undistort --object-dir /workspace/data/deform360/raw/001-rope --output-dir /workspace/data/deform360/processed/001-rope --episodes 0 --cameras brics-odroid-001_cam0 brics-odroid-001_cam1
deform360-process-tactile --object-dir /workspace/data/deform360/raw/001-rope --aligned-dir /workspace/data/deform360/processed/001-rope --episodes 0
deform360-annotate robot --aligned-dir /workspace/data/deform360/processed/001-rope --object-dir /workspace/data/deform360/raw/001-rope --episodes 0 --no-plot
```

No research implementation was patched. The `fetch_sample.py` and `check_sample.py` scripts only select and validate data. `Dockerfile` pins the small core environment; the optional `[processing]` stack was not installed.

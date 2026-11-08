# PhysTwin paper verification record

Date: 2026-11-07. Source: [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_PhysTwin_Physics-Informed_Reconstruction_and_Simulation_of_Deformable_Objects_from_Videos_ICCV_2025_paper.pdf) and [official repository](https://github.com/Jianghanxiao/PhysTwin), commit `81c718790a37e5e0102eb77af2c6edd34a9db25f`. Hardware: RTX 5060 Ti 16 GB; isolated CUDA 12.8 Docker image `deformable-phystwin:inference-cu128`. All checks below used released [PhysTwin data](https://huggingface.co/datasets/Jianghanxiao/PhysTwin/tree/main).

**Overall: PARTIAL paper reproduction.** The released 22-scene 3D PhysTwin results reproduce the paper's rounded Chamfer and tracking entries. The released rope case completes physics, dynamic rendering, and all six metrics. The full 22-scene 2D table, unseen-interaction transfer, independent reconstruction, comparator methods, and application demonstrations remain unverified.

## 1. Official inference and dynamic rendering — PASS for one scene

- `single_lift_rope` released checkpoint: 50-frame, 2,148-particle rollout at 667 substeps/frame completed on GPU. Output: `outputs/phystwin/single_lift_rope/checkpoint_rollout_50frames.npy`; log: `logs/phystwin_rollout.log`.
- Local trajectory versus released `experiments/single_lift_rope/inference.pkl`: maximum absolute coordinate difference `0.000624478 m`; mean absolute difference `0.0000233864 m`. This is a close numerical match, not a bitwise match.
- The repository's `gs_render_dynamics.py` ran with the released trajectory, Gaussian scene, and camera inputs. It rendered 50 frames from each of three views, 150 PNGs in `outputs/phystwin/gaussian_output_dynamic/single_lift_rope/`; log: `logs/phystwin_dynamic_render.log`. The model retained 38,476 Gaussians after the repository's opacity filter.
- Static native and gsplat render checks passed separately. The released isotropic Gaussian scale was expanded to three equal values for the gsplat smoke; the official dynamic renderer used its own filtering and rendering code.

## 2. Evaluation inputs — PASS for rope; PARTIAL for full paper

- Complete `single_lift_rope` raw observation folder and processed data, including RGB-D frames, masks, calibration, 3D track annotations, and its 35/15 train/test frame split, were extracted from the official archive. The rope Gaussian training inputs, human masks, appearance model, optimal physics parameters, checkpoint, and released inference are also present.
- For all 22 scenarios, the released `final_data.pkl`, `split.json`, `gt_track_3d.pkl`, and `inference.pkl` files are present. These support the complete released-output 3D evaluation. The raw RGB-D and masks for the other 21 scenarios were not fetched for 2D evaluation or from-raw reconstruction.
- The selected source archives were accessed by HTTP byte ranges. The full multi-gigabyte `data.zip` archive was not downloaded. `scripts/phystwin/sample.sha256` records checksums for the initial rope physics and static render inputs; `scripts/phystwin/all_3d.sha256` covers all 88 released 3D evaluation files.

## 3. Paper metrics — PASS for released 3D outputs; PASS for rope 2D

The official single-direction Chamfer function and the official tracking correspondence/error formula were run on all 22 released `inference.pkl` trajectories. Scene means match the paper's rounded PhysTwin 3D entries in Table 1:

| Split | Chamfer, measured | Paper Table 1 | Tracking, measured | Paper Table 1 |
| --- | ---: | ---: | ---: | ---: |
| Training / resimulation | 0.005271 m | 0.005 m | 0.008978 m | 0.009 m |
| Held-out / future prediction | 0.011579 m | 0.012 m | 0.022019 m | 0.022 m |

Per-scene values: `outputs/phystwin/metrics_3d_all.json`; log: `logs/phystwin_all_3d_eval.log`. These values evaluate **released trajectories**; they do not demonstrate independent training of 22 models.

The repository's original `evaluate_chamfer.py` and `evaluate_track.py` were run independently on the same 22 cases. Their `results/final_results.csv` and `results/final_track.csv` values match every per-scene wrapper value exactly (maximum absolute difference `0.0`); see `logs/phystwin_official_3d_comparison.log`.

For the rope case, the local rollout and released inference produced similar 3D results:

| Rope split | Released Chamfer | Local Chamfer | Released track | Local track |
| --- | ---: | ---: | ---: | ---: |
| Train, frames 1–34 | 0.003695 m | 0.003695 m | 0.004837 m | 0.004840 m |
| Test, frames 35–49 | 0.010783 m | 0.010652 m | 0.017073 m | 0.016952 m |

Rope 3D data: `outputs/phystwin/single_lift_rope/metrics_3d.json`; log: `logs/phystwin_rope_3d_eval.log`.

The repository's `gaussian_splatting/evaluate_render.py` ran on the 50 dynamic rope frames at view 0 using its object and human masks. Results:

| Rope split | PSNR | SSIM | LPIPS | IoU |
| --- | ---: | ---: | ---: | ---: |
| Train, frames 1–34 | 31.1227 | 0.9852 | 0.0093 | 0.7860 |
| Test, frames 35–49 | 27.9149 | 0.9819 | 0.0175 | 0.6457 |

2D output: `outputs/phystwin/results/output_dynamic.txt`; log: `logs/phystwin_rope_2d_eval.log`. These single-scene values should not be compared directly with the paper's 22-scene averages.

## 4. Three paper tasks — PARTIAL

- **Reconstruction and resimulation:** released-output 3D metrics verified across 22 scenarios; full 2D aggregation remains open.
- **Future prediction:** held-out 3D metrics verified across 22 scenarios using their released 7:3 splits; full 2D aggregation remains open.
- **Generalization to unseen interactions:** not run. The 22 standard scenario outputs are not an evaluation of a model transferred from one interaction to a different one. A source-to-target case pairing, registration run, transferred trajectory, and the Table 2 six metrics are still needed.

## 5. Independent reconstruction and training — NOT VERIFIED

The released processed data and parameters were used. The image was built for inference and evaluation; it does not include `sam2`, `groundingdino`, or `TRELLIS`, which the repository's raw-video processing scripts import. The GroundingDINO checkpoint is also absent; see `logs/phystwin_training_preflight.log`. Consequently raw RGB-D processing, zero-order optimization, first-order training, and Gaussian appearance training were not executed. The released trajectories in item 3 cannot establish convergence or reproducibility of those optimization stages.

## 6. Comparator methods and applications — NOT VERIFIED

The cloned PhysTwin repository does not contain implementations of its adapted Spring-Gaus or GS-Dynamics comparisons, so the comparative rows in Tables 1 and 2 were not rerun. Interactive control, teleoperation, and robot planning demonstrations were also not tested in this headless inference run. Their paper claims remain separate from the PhysTwin released-output metrics above.

## Reproduction

Run `bash scripts/phystwin/reproduce.sh` from the workspace root with the existing image and dataset. For a clean machine, pass `--fetch --build` to retrieve the selected official archive members and rebuild the isolated images. The script runs GPU smoke, local rollout, rope 3D metrics, static and local dynamic rendering, all-scene 3D and 2D metrics, the original 3D CSV evaluators, and a per-scene equivalence check; logs are written to `logs/phystwin_verification_*.log`.

The earlier nine-stage script passed on 2026-11-07. The consolidated `scripts/phystwin/reproduce.sh` entrypoint also passed end to end after refactoring; it covers the 22-scene 2D evaluation and bounded training checks. Its console log is `logs/phystwin_reproduction_run.log`.

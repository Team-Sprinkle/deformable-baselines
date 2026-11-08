# PhysTwin remaining verification

Date: 2026-11-07. Pinned [PhysTwin source](https://github.com/Jianghanxiao/PhysTwin): `81c718790a37e5e0102eb77af2c6edd34a9db25f`. Original public `proj-QQTT` transfer source: `0648a2bb16f4dcb465039bde485208a173a747cb`. Evaluation uses released assets from the [PhysTwin dataset](https://huggingface.co/datasets/Jianghanxiao/PhysTwin/tree/main), not independently trained 22-scene models. Hardware: RTX 5060 Ti 16 GB; image: `deformable-phystwin:inference-cu128`.

## 1. Full 22-scene 2D released-output evaluation — PASS

The official `gs_render_dynamics.py` consumes the released `experiments/<scene>/inference.pkl`, iteration-10000 appearance point cloud, and Gaussian camera source. The official `gaussian_splatting/evaluate_render.py` evaluates view 0 with object and human masks, ignores training frame 0, and frame-weights the scene totals. Input manifests are `scripts/phystwin/paper2d_{data,cfg,gaussian}_members.txt`; the selected 11,148 files have SHA-256 values in `scripts/phystwin/paper2d_inputs.sha256`. The 22 released inference files and splits are separately covered by `scripts/phystwin/all_3d.sha256`.

Current entrypoint: `bash scripts/phystwin/reproduce.sh --fetch` includes the selected data fetch, 22-scene rendering, and official 2D evaluation. The data fetch used HTTP byte ranges and each selected archive request was below the 5 GB limit; no whole `data.zip` download was needed. The official renderer runs unchanged; source scenes were copied into `outputs/phystwin/working/` because its scene loader writes `points3D.ply` during headless execution. Inputs remain read only. Rendering logs: `logs/phystwin_paper2d_render_all.log` and per-scene `logs/phystwin_paper2d_render_<scene>.log`.

All 2,423 view-0 frames rendered. The official evaluator scored 1,666 train and 735 future frames (2,401 total). The batch runner was fixed to include the final CSV row lacking a newline; the first evaluator attempt exposed the missing 116-frame `double_lift_cloth_1` render, and the corrected batch plus evaluator passed. The earlier rope images from the local-rollout check were replaced with an official render driven by the released `inference.pkl`. No scientific source code was patched. Official metric log: `logs/phystwin_paper2d_all_eval.log`; official table: `outputs/phystwin/results/output_dynamic.txt` (SHA-256 `1d8f62e4504070ee3e3458bfa53b58264b4709e5b0b9884c75937a813462b468`); machine-readable export: `outputs/phystwin/metrics_2d_all.json`.

| Split | Metric | Measured | [Paper Table 1](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_PhysTwin_Physics-Informed_Reconstruction_and_Simulation_of_Deformable_Objects_from_Videos_ICCV_2025_paper.pdf) | Difference from rounded paper value |
| --- | --- | ---: | ---: | ---: |
| Train/resimulation | PSNR | 28.213904 | 28.214 | -0.000096 |
| Train/resimulation | SSIM | 0.944931 | 0.945 | -0.000069 |
| Train/resimulation | LPIPS | 0.033607 | 0.034 | -0.000393 |
| Train/resimulation | IoU | 84.3768% | 84.4% | -0.0232 percentage points |
| Future/test | PSNR | 25.617292 | 25.617 | +0.000292 |
| Future/test | SSIM | 0.940507 | 0.941 | -0.000493 |
| Future/test | LPIPS | 0.055104 | 0.055 | +0.000104 |
| Future/test | IoU | 72.5169% | 72.5% | +0.0169 percentage points |

Every measured aggregate rounds to the paper's reported value. Per-scene values below are from the official evaluator, rounded only for display; the full six-decimal values are in its text file and JSON export.

| Scene | Train PSNR | SSIM | LPIPS | IoU % | Future PSNR | SSIM | LPIPS | IoU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| double_lift_cloth_1 | 29.949 | 0.957 | 0.034 | 95.1 | 25.062 | 0.933 | 0.072 | 88.3 |
| double_lift_cloth_3 | 28.736 | 0.885 | 0.040 | 96.3 | 22.832 | 0.866 | 0.106 | 84.2 |
| double_lift_sloth | 27.914 | 0.942 | 0.027 | 88.0 | 21.966 | 0.904 | 0.101 | 62.2 |
| double_lift_zebra | 27.338 | 0.957 | 0.016 | 85.0 | 23.199 | 0.936 | 0.055 | 64.1 |
| double_stretch_sloth | 26.315 | 0.936 | 0.035 | 84.8 | 26.690 | 0.939 | 0.031 | 85.8 |
| double_stretch_zebra | 26.599 | 0.955 | 0.026 | 78.4 | 26.030 | 0.953 | 0.031 | 74.4 |
| rope_double_hand | 28.049 | 0.976 | 0.020 | 72.1 | 27.981 | 0.976 | 0.020 | 70.3 |
| single_clift_cloth_1 | 30.370 | 0.956 | 0.031 | 95.7 | 26.995 | 0.943 | 0.049 | 91.2 |
| single_clift_cloth_3 | 29.448 | 0.885 | 0.036 | 96.9 | 28.943 | 0.884 | 0.045 | 96.9 |
| single_lift_cloth | 27.492 | 0.902 | 0.070 | 80.6 | 24.937 | 0.904 | 0.106 | 62.4 |
| single_lift_cloth_1 | 30.088 | 0.965 | 0.028 | 91.7 | 23.919 | 0.958 | 0.061 | 55.7 |
| single_lift_cloth_3 | 28.294 | 0.900 | 0.053 | 94.7 | 23.968 | 0.918 | 0.095 | 76.9 |
| single_lift_cloth_4 | 23.739 | 0.935 | 0.073 | 84.6 | 21.162 | 0.938 | 0.085 | 64.1 |
| single_lift_dinosor | 29.502 | 0.973 | 0.022 | 90.9 | 25.926 | 0.958 | 0.050 | 83.1 |
| single_lift_rope | 31.123 | 0.985 | 0.009 | 78.6 | 27.915 | 0.982 | 0.017 | 64.6 |
| single_lift_sloth | 29.457 | 0.956 | 0.017 | 90.3 | 24.792 | 0.946 | 0.054 | 75.8 |
| single_lift_zebra | 28.179 | 0.962 | 0.014 | 86.2 | 23.750 | 0.945 | 0.055 | 58.8 |
| single_push_rope | 31.523 | 0.987 | 0.009 | 79.3 | 25.431 | 0.977 | 0.026 | 48.7 |
| single_push_rope_1 | 32.393 | 0.980 | 0.008 | 80.4 | 31.954 | 0.981 | 0.011 | 77.4 |
| single_push_rope_4 | 29.826 | 0.986 | 0.011 | 58.6 | 29.481 | 0.984 | 0.010 | 56.8 |
| single_push_sloth | 26.361 | 0.941 | 0.037 | 81.9 | 23.720 | 0.931 | 0.071 | 69.9 |
| weird_package | 27.957 | 0.959 | 0.039 | 74.0 | 26.432 | 0.968 | 0.042 | 37.3 |

## 2. Unseen-interaction transfer — BLOCKED for paper Table 2

The [paper with supplement](https://jianghanxiao.github.io/phystwin-web/phystwin.pdf) says the transfer benchmark has **11 same-object interaction pairs and 22 directed experiments**, and gives a sloth one-hand lift → two-hand leg-stretch example. It does not enumerate all 11 named pairs. The original public transfer runner is `data/phystwin/vendor/proj-QQTT/script_outdomain.py`. It reads `out_domain.csv` and runs both directions for every listed pair, but that pair-list file is absent from the original repository and official dataset archive indices, including the newly indexed `additional_data.zip` (`logs/phystwin_additional_data_index.log`). That extra archive contains 11 further cloth scenes, not transfer outputs or a pair manifest. The runner defaults imply `single_push_rope` and `rope_double_hand`, but defaults are not evidence that this is a published Table 2 pair. The alignment code `data_process/outdomain_align.py` requires first-frame RGB and masks, processed point clouds/masks, camera calibration, a source shape mesh, and SuperPoint/SuperGlue weights; the two matcher weights are absent from that checkout. It performs feature matching, PnP, ICP, optional ARAP deformation, then saves `final_points.pkl`. The transfer simulator `outdomain_exp.py` uses source optimal physics parameters/checkpoint, target `final_data.pkl`, resets spring rest lengths, and rebuilds controller attachments. This matches the [author's explanation in issue 45](https://github.com/Jianghanxiao/PhysTwin/issues/45).

No transfer trajectory or Table 2 3D/2D metric was produced. The [paper's Table 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_PhysTwin_Physics-Informed_Reconstruction_and_Simulation_of_Deformable_Objects_from_Videos_ICCV_2025_paper.pdf) PhysTwin targets are CD 0.013 m, tracking 0.018 m, IoU 72.18%, PSNR 26.199, SSIM 0.938, LPIPS 0.047. The original `evaluate_outdomain.py` also has author-machine absolute paths and an explicit tracking-metric TODO. The 22 standard test splits are excluded from this transfer claim. Evidence: `logs/phystwin_transfer_comparator_preflight.log` and the pinned original transfer source.

## 3. From-raw-video reconstruction — PARTIAL

One original RGB-D stage ran: the raw-point-cloud check in `scripts/phystwin/reproduce.sh` calls the official `get_pcd_from_data` on rope frame 0 and compares with its released `pcd/0.npz`. Colors and valid-depth mask match exactly. Valid 3D points differ by at most 0.0057613887 m; all pixels differ by at most 0.2518829962 m where invalid depths are included. Therefore the generated points do not reproduce the released artifact exactly. Log: `logs/phystwin_raw_pcd_smoke.log`.

The existing inference image lacks `sam2`, `groundingdino`, `TRELLIS`, `pyrealsense2`, and the GroundingDINO checkpoint (`logs/phystwin_training_preflight.log`). Those are blockers to the full raw RGB-D segmentation/shape path.

The bounded GPU stage checks passed on the **released processed rope scene**, with no released physics checkpoint used for the new training runs:

- One CMA-ES generation, 11 function evaluations over two training frames, best objective `4.328182512836065e-06`; new `outputs/phystwin/training_smoke/experiments_optimization/single_lift_rope/optimal_params.pkl` (551 bytes). Log: `logs/phystwin_cma_training_smoke.log`.
- One first-order epoch over one frame transition, initialized from that new CMA output, loss `4.361618721304694e-06`; new `outputs/phystwin/training_smoke/experiments/single_lift_rope/train/best_0.pth` (175,757 bytes). The checkpoint contains 14,094 finite spring stiffness values and five optimizer-state entries (`logs/phystwin_gradient_checkpoint_validation.log`). Training log: `logs/phystwin_gradient_training_smoke.log`. Warp warned that `set_control_points` was recorded with `enable_backward=False`, so gradient correctness is not established by this smoke.
- Two official Gaussian appearance iterations from the rope observation, with one optimizer update before iteration 2 and a new `outputs/phystwin/training_smoke/gaussian_rope/point_cloud/iteration_2/point_cloud.ply`. Log: `logs/phystwin_gaussian_training_smoke.log`.

The replay log reports CMA best objective `4.328664090280654e-06` and gradient loss `4.361597802926553e-06`; the first-run values above differ slightly, so these smoke runs are numerically close but not bitwise repeatable.

The single `scripts/phystwin/reproduce.sh` entrypoint runs the CMA, gradient, and Gaussian checks. The local check code suppresses only diagnostic Open3D videos and disables W&B logging for headless execution. The official physics, CMA, gradient update, and Gaussian training implementations were not modified. These short runs demonstrate executable stages, not convergence or independent paper metrics.

## 4. Comparators and applications — BLOCKED for paper comparisons and demonstrations

The [supplement](https://jianghanxiao.github.io/phystwin-web/phystwin.pdf) says Spring-Gaus was adapted with controller springs and a shape-prior Gaussian initialization, while GS-Dynamics was augmented with PhysTwin's Gaussian blending renderer. The pinned `PhysTwin/` checkout has no runnable adapted versions, trained outputs, or benchmark setup for these modifications. The original `proj-QQTT` checkout contains a Spring-Gaus **evaluator** with absolute paths to another machine, but no corresponding released prediction images; it cannot establish the comparator rows. The original transfer and GNN evaluation scripts likewise expect separate outputs. No comparator metric was invented.

The pinned `PhysTwin/interactive_playground.py` needs live keyboard/Open3D visualization. The headless Gradio entry point mentioned in the newer README is absent at this pinned commit. The original `interactive_robot_teleop.py` expects an author-machine episode path/calibration and an external robot-control workflow. No interactive or robot application run was claimed. Evidence: `logs/phystwin_transfer_comparator_preflight.log` and inspected source paths.

## Reproduction

`bash scripts/phystwin/reproduce.sh` validates selected inputs against SHA-256, renders any missing 2D scene, invokes the official evaluator when its 22-scene table is absent, validates all 22 finite metric rows, exports JSON, and reruns the bounded raw point-cloud, CMA, gradient, and Gaussian checks. `--fetch` retrieves the selected official ZIP members on a clean workspace; `--force` recomputes renders and metrics. It uses `/tmp/deformable-baselines-gpu.lock` around GPU work. The consolidated entrypoint passed end to end after refactoring. The official 22-scene metric file retained its recorded SHA-256 value after the rope scene was rerendered. Historical log: `logs/phystwin_remaining_reproduction_run.log` and stage logs `logs/phystwin_replay_{raw_pcd,cma,gradient,gaussian}.log`.

The prior nine-stage inference/3D verification is unchanged; see `reports/phystwin_full_paper_verification.md` and `outputs/phystwin/metrics_3d_all.json`. It verifies the released 22-scene 3D Table 1 numbers and a local rope rollout, separate from the remaining tasks above.

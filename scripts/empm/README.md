# EMPM reproduction

From the workspace root, run:

```bash
bash scripts/empm/reproduce.sh
```

The script builds missing CUDA images, then runs the synthetic Warp MPM step, CUDA extension checks, PyTorch3D Chamfer/backward, and the official trainer import. Use `--build` to rebuild the images. Results are in [the verification report](../../reports/empm_followup.md); logs and outputs go to `logs/` and `outputs/empm/`.

## Remaining tasks

- Obtain the official `double_lift_sloth_test` RGB-D observations, calibration files, metadata, and dataset license. The inspected official links do not supply them.
- Complete Grounded-SAM-2 and GroundingDINO preprocessing dependencies and model resources.
- Run official processing, optimization, checkpoint rollout, rendering, and paper metrics with the official sample.

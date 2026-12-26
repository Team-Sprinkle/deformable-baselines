# Deform360 reproduction

From the workspace root, run:

```bash
bash scripts/deform360/reproduce.sh
```

The script builds the core image, downloads the selected public sample, processes two cameras and four tactile sensors, annotates robot pose, validates outputs, and runs the core tests. Results are in [the bounded reproduction report](../../reports/deform360_reproduction.md); outputs and logs go to `data/deform360/` and `logs/`.

## Remaining tasks

- [Deform360 contact and tactile TODO](TODO.md)
- Verify optional GPU annotation stages, including SAM3, Splatfacto, depth, and tracking, with their required models.
- Reproduce world-model training, rollout, and paper metrics when the implementation and checkpoints are released.

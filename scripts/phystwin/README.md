# PhysTwin reproduction

From the workspace root, run:

```bash
bash scripts/phystwin/reproduce.sh
```

On a clean checkout with initialized submodules, use `--fetch --build`. `--force` recomputes all 22 scene renders and 2D metrics. The script checks released inputs, runs the 50-frame rope rollout, reproduces the released 3D and 2D evaluations, and executes bounded raw-data and training checks. See [the verification record](../../reports/phystwin_full_paper_verification.md) and [the remaining-verification report](../../reports/phystwin_remaining_verification.md) for measured results. Outputs and logs go to `outputs/phystwin/` and `logs/`.

## Remaining tasks

- Obtain the unseen-interaction pair manifest, matcher weights, and transfer outputs; reproduce all 11 pairs in both directions and evaluate them.
- Resolve the raw point-cloud difference, then run the full raw-video-to-model pipeline on an original scene.
- Train physics and Gaussian stages to convergence independently and compare with the released results.
- Reproduce the Spring-Gaus and GS-Dynamics comparisons and application demonstrations with their required code and assets.

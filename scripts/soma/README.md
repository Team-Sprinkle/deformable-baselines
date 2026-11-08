# SoMA reproduction

From the workspace root, run:

```bash
bash scripts/soma/reproduce.sh
```

Download the [official sample archive](https://drive.google.com/file/d/1E0w6WLQMVg2X4Z6AHTAAV-6Ovwo5Yv9l/view?usp=sharing) as `soma_data_sample.tar.gz`, then extract it from the workspace root:

```bash
mkdir -p data/soma
mv /path/to/soma_data_sample.tar.gz data/soma/
echo '91a1e961cf4b45e776b8c1995ce2452515bf29da621ec20a10430cc6dce77ce1  data/soma/soma_data_sample.tar.gz' | sha256sum -c -
tar -xzf data/soma/soma_data_sample.tar.gz -C data/soma
bash scripts/soma/reproduce.sh
```

The script builds the single `deformable-soma:repro-cu128` image if missing and checks dependency operations, both model initializations, a real-sample forward pass, and one optimizer update. SoMA, its Gaussian Python source, MMCV, and DGL are included in the image; only the sample data and test helpers are mounted. Add `--with-pytorch3d` to build and run the optional PyTorch3D dependency probe. Clone with `--recurse-submodules` so DGL's required nested sources are present. Results are in [the verification report](../../reports/soma_followup.md).

## Remaining tasks

- Obtain released stage 1 and stage 2 trained checkpoints, or train both stages to convergence.
- Run a trained rollout, rendering, and quantitative paper evaluation.
- Consider replacing the checked-in MMCV source snapshot with a pinned archive fetch plus SHA-256 verification if repository size becomes a concern.

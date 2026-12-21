# Sponge 3DGS → PhysGaussian MPM

The default input is the repository-curated static dataset at `generated_data/physgaussian/sponge`. Create only that input with:

```bash
bash scripts/curate_synthetic_data.sh --static
```

Run the verified sponge reconstruction and elastic compression experiment:

```bash
bash scripts/physgaussian/run_sponge.sh
```

If the default static dataset is absent, `run_sponge.sh` generates it automatically. To use another NeRF/3DGS-compatible static dataset, set `SPONGE_DATA_DIR` to its absolute directory. To change the training length, set `SPONGE_GS_ITERATIONS`; the default is 7,000.

The script trains the static Gaussian model at half input resolution for 7,000
iterations, then runs 60 MPM frames. The upper particle layer moves downward for
0.15 seconds and is released while the lower layer remains fixed.

Outputs:

```text
outputs/physgaussian/sponge_3dgs/point_cloud/iteration_7000/point_cloud.ply
outputs/physgaussian/sponge_mpm_7000/output_30fps.mp4
outputs/physgaussian/sponge_mpm_7000/simulation_ply/
```

The first Docker build applies a CUDA 12.8 compatibility include to the pinned
`simple-knn` source. The pinned upstream source is included in this repository
as the `PhysGaussian/` submodule. Initialize it with:

```bash
git submodule update --init --recursive PhysGaussian
```

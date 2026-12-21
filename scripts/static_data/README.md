# Static object → NeRF/3DGS dataset

This pipeline converts an arbitrary static Blender-supported asset into a deterministic multi-view dataset compatible with the original 3D Gaussian Splatting Blender loader. It does not simulate deformation. PhysGaussian applies MPM after a static Gaussian model has been trained.

From the repository root, the reproducible procedural sponge example is:

```bash
bash scripts/curate_synthetic_data.sh --static
```

Use `--smoke` for 4 training and 2 test views at 128 px, or `--overwrite` to replace a completed output. The command generates its own license-free `sponge.blend`, so no external asset is needed. Its default output is `generated_data/physgaussian/sponge`; smoke output uses `sponge_smoke`. The lower-level commands below are for custom assets and parameter changes.

## Outputs

```text
dataset/object_id/
├── train/*.png
├── test/*.png
├── mask/{train,test}/*.png
├── depth/{train,test}/*.exr       # optional
├── normal/{train,test}/*.exr      # optional
├── transforms_train.json
├── transforms_test.json
├── metadata.json
└── validation_report.json
```

RGBA renders and masks use a transparent background. Camera transforms are OpenGL/Blender camera-to-world matrices: the camera looks along local `-Z`, with local `+Y` up. Lighting is fixed within a scene; only camera pose changes between views.

Supported asset formats are `.blend`, `.fbx`, `.glb`, `.gltf`, `.obj`, and `.ply`. Imported geometry is centered in X/Y, placed on Z=0, and uniformly scaled so its largest bounding-box dimension equals `--target-extent`. The original bounds, normalization transform, source SHA-256, render settings, and optional physical dimensions are recorded in `metadata.json`.

## Local usage

Blender 4.0 or newer is recommended.

```bash
python scripts/static_data/build_dataset.py \
  --asset /absolute/path/to/sponge.glb \
  --output /absolute/path/to/data/sponge_001 \
  --train-views 120 \
  --test-views 24 \
  --resolution 800 \
  --physical-size 0.20 0.10 0.05 \
  --with-depth \
  --with-normal
```

Use `--blender /path/to/blender` or set `BLENDER_BIN` if Blender is not on `PATH`. `--engine cycles` is slower but usually gives higher-fidelity material rendering. The default Eevee renderer is useful for dataset iteration.

For a bounded installation smoke test without an external asset:

```bash
python scripts/static_data/build_dataset.py \
  --primitive monkey \
  --output /tmp/static-data-smoke \
  --train-views 4 \
  --test-views 2 \
  --resolution 128 \
  --with-depth \
  --with-normal \
  --overwrite
```

To exercise the actual OBJ importer rather than a Blender primitive, replace `--primitive monkey` with:

```bash
--asset scripts/static_data/tests/cube.obj
```

## Three procedural deformable-object examples

The repository can generate a rounded sponge, a curved rope, and a soft ball without downloading third-party assets. These files define static appearance and geometry only; their MPM material models are assigned later in PhysGaussian.

```bash
blender --background --factory-startup \
  --python scripts/static_data/generate_example_assets.py -- \
  --output /absolute/path/to/example_assets
```

Run `build_dataset.py` once for each generated `.blend` file. For a quick test, use 12 training views, 4 test views, and 256px images. A production 3DGS run should use approximately 100–150 training views and a higher resolution.

## Docker

The image contains Ubuntu's Blender package and runs the same host-side scripts.

```bash
docker build -t deformable-static-data -f docker/static_data/Dockerfile .
docker run --rm \
  -v "$PWD:/workspace" \
  -v /absolute/path/to/assets:/assets:ro \
  -v /absolute/path/to/output:/output \
  deformable-static-data \
  --asset /assets/sponge.glb \
  --output /output/sponge_001 \
  --train-views 120 \
  --test-views 24
```

The Docker build context must be the repository root (`.`), because the image entrypoint calls the checked-in scripts from `/workspace`.

## Optional 3DGS training

Pass a prepared checkout of the original `gaussian-splatting` repository. Its Python/CUDA environment must already be active; Blender is a separate process and does not need those packages.

```bash
python scripts/static_data/build_dataset.py \
  --asset /absolute/path/to/sponge.glb \
  --output /absolute/path/to/data/sponge_001 \
  --gaussian-repo /absolute/path/to/gaussian-splatting \
  --gaussian-output /absolute/path/to/models/sponge_001
```

The expected PhysGaussian input is then:

```text
/absolute/path/to/models/sponge_001/point_cloud/iteration_30000/point_cloud.ply
```

The source asset must be legally usable and physically suitable. For volumetric MPM/internal filling, prefer closed, consistently oriented, watertight meshes and retain real-world dimensions in `--physical-size`.

## Curation checklist

Before training 3DGS, confirm:

1. `validation_report.json` exists and reports the requested train/test counts.
2. The physical dimensions in `metadata.json` match the intended MPM scale.
3. The object is visible from all required views and the masks are non-empty.
4. The mesh is closed and watertight if the later MPM configuration fills its interior.
5. `transforms_train.json` and `transforms_test.json` remain beside their image directories; do not move only the PNG files.

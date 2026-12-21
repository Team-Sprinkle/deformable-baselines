# Synthetic dynamic RGB-D data

This pipeline generates a deterministic, procedural deformable-object sequence
with Blender. Its raw RGB-D layout matches the input convention used by
PhysTwin and EMPM, while preserving exact synthetic masks, controller motion,
and deformed mesh vertices as additional ground truth.

The first scenario is `cloth_push`: a visible spherical hand proxy pushes a
pinned cloth sheet and retreats. Blender Cloth supplies the deformation. This
is suitable for testing RGB-D preprocessing, segmentation, tracking, camera
lifting, and elastic-system identification. Blender Cloth parameters are not
MPM constitutive parameters, so this dataset must not be used to claim recovery
of ground-truth Young's modulus, Poisson ratio, or plastic yield stress.

From the repository root, create the standard curated example with:

```bash
bash scripts/curate_synthetic_data.sh --dynamic
```

This is the recommended entrypoint because it builds the Docker environment, renders all three cameras, encodes videos, and validates the full output contract. Use `--smoke` for a 12-frame 96×72 check, or `--overwrite` to replace a completed output. The default output is `generated_data/empm/cloth_push_001`; smoke output uses `cloth_push_smoke`. No external mesh or texture is required.

## Quick start with Docker

The host does not need Blender, NumPy, Pillow, or FFmpeg.

```bash
docker build -t deformable-synthetic-data -f docker/synthetic_data/Dockerfile .

docker run --rm \
  -v "$PWD:/workspace" \
  -v "$PWD/generated_data:/output" \
  deformable-synthetic-data \
  --output /output/cloth_push_001 \
  --frames 90 \
  --width 640 \
  --height 480 \
  --save-blend
```

For a bounded CPU smoke test:

```bash
docker run --rm \
  -v "$PWD:/workspace" \
  -v /tmp:/output \
  deformable-synthetic-data \
  --output /output/cloth_push_smoke \
  --frames 12 \
  --width 80 \
  --height 60 \
  --without-video \
  --overwrite
```

## Local use

Blender 4.x and FFmpeg are recommended.

```bash
python scripts/synthetic_data/build_dataset.py \
  --blender /path/to/blender \
  --output "$PWD/generated_data/cloth_push_001" \
  --frames 90 \
  --fps 30 \
  --width 640 \
  --height 480 \
  --save-blend
```

Use `--engine cycles` for slower photorealistic rendering. Eevee is the default
because it is much faster for dataset iteration.

## Output layout

```text
cloth_push_001/
├── color/
│   ├── 0/{0..N-1}.png
│   ├── 1/{0..N-1}.png
│   ├── 2/{0..N-1}.png
│   └── {0,1,2}.mp4
├── depth/{0,1,2}/{0..N-1}.npy
├── mask/
│   ├── {0,1,2}/0/{0..N-1}.png       # deformable object
│   ├── {0,1,2}/1/{0..N-1}.png       # controller
│   └── mask_info_{0,1,2}.json
├── ground_truth/vertices/{0..N-1}.npz
├── actions.npz
├── calibrate.pkl
├── metadata.json
├── validation_report.json
└── scene.blend                         # only with --save-blend
```

Depth arrays are unsigned 16-bit axial depths in millimeters, matching the
released PhysTwin/EMPM loaders. `metadata.json` contains three camera
intrinsics, image dimensions, FPS, depth conventions, and physics settings.
`calibrate.pkl` contains OpenCV-camera-to-world matrices: +X points right, +Y
points down, and +Z points forward. `serial_numbers` contains stable synthetic
camera names. The metadata also disables EMPM's legacy camera-1 correction,
which belongs to its released physical capture. Only load pickle files from
trusted sources.

`exact_masks: true` marks the rendered masks as ground truth. Disable the
Grounded-SAM segmentation stage in the upstream preprocessing scripts so these
masks are not overwritten.

## Using it with PhysTwin or EMPM

After a clean clone, apply the repository-owned compatibility patches once:

```bash
bash scripts/synthetic_data/apply_upstream_compat.sh
```

The command is idempotent. It preserves the pinned upstream commits while
teaching their loaders to use exported image dimensions and the synthetic
camera-offset metadata.

The generated case directory can be placed below either project's
`data/different_types` directory. Exact masks are already included, so the
Grounded-SAM step may be skipped. CoTracker and point-cloud lifting can still be
run to test the released perception path. The generated `color/<camera>.mp4`
files support EMPM's video segmentation entrypoint.

The bundled EMPM loader reads `apply_empm_camera_1_offset` from metadata. It
defaults to the legacy correction for released captures, while this generator
sets it to `false`. Both bundled 3DGS loaders read the actual exported image
dimensions instead of assuming a dataset-specific resolution.

Recommended curation sequence:

1. Run the smoke command and inspect `color/{0,1,2}.mp4` plus `validation_report.json`.
2. Run the production command at 640×480, 90 frames, and 30 FPS.
3. Preserve the whole case directory; RGB, depth, masks, calibration, actions, and metadata are one atomic sample.
4. Skip Grounded-SAM because the rendered masks are exact.
5. Run the normal CoTracker/point-lifting or EMPM preprocessing stages if the experiment is meant to test those components.

For dataset diversity, vary `--seed`, camera/render parameters, controller trajectories, cloth geometry, and cloth settings in `render_blender.py`, and give every variant a new output directory. Record any added scenario parameters in `metadata.json`. Changing only textures or lighting produces appearance diversity, not new physical dynamics.

## Extending the pipeline

Add new scenarios as scene-construction functions in `render_blender.py` while
preserving the output contract. For ground-truth MPM material parameters,
replace Blender Cloth with Warp/Taichi MPM, export the simulated surface for
each frame, and keep Blender only as the renderer.

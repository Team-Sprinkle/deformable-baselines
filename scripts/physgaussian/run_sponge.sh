#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dependency_dir=${PHYSGAUSSIAN_DIR:-"$root_dir/PhysGaussian"}
data_dir=${SPONGE_DATA_DIR:-"$root_dir/generated_data/physgaussian/sponge"}
image=deformable-physgaussian:cu128
model_dir="$root_dir/outputs/physgaussian/sponge_3dgs"
simulation_dir="$root_dir/outputs/physgaussian/sponge_mpm_7000"
config_file="$root_dir/configs/physgaussian/sponge_compression.json"
iterations=${SPONGE_GS_ITERATIONS:-7000}

if [[ ! -f "$dependency_dir/gs_simulation.py" ]]; then
  echo "PhysGaussian source is missing at: $dependency_dir" >&2
  echo "Run: git submodule update --init --recursive PhysGaussian" >&2
  exit 1
fi

if [[ ! -f "$data_dir/transforms_train.json" ]]; then
  if [[ -n "${SPONGE_DATA_DIR:-}" ]]; then
    echo "SPONGE_DATA_DIR does not contain transforms_train.json: $data_dir" >&2
    exit 1
  fi
  echo "Static sponge data is missing; generating it from repository assets."
  bash "$root_dir/scripts/curate_synthetic_data.sh" --static
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build \
    -t "$image" \
    -f "$root_dir/docker/physgaussian/Dockerfile" \
    "$dependency_dir"
fi

mkdir -p "$model_dir" "$simulation_dir"

if [[ ! -f "$model_dir/point_cloud/iteration_${iterations}/point_cloud.ply" ]]; then
  docker run --rm --gpus 'device=0' --shm-size=8g \
    --user "$(id -u):$(id -g)" \
    -v "$data_dir:/data/sponge" \
    -v "$model_dir:/outputs/sponge" \
    "$image" gaussian-splatting/train.py \
    -s /data/sponge \
    -m /outputs/sponge \
    --iterations "$iterations" \
    --test_iterations "$iterations" \
    --save_iterations "$iterations" \
    --eval \
    --resolution 2
fi

docker run --rm --gpus 'device=0' --shm-size=8g \
  -v "$model_dir:/model:ro" \
  -v "$config_file:/config/sponge.json:ro" \
  -v "$simulation_dir:/output" \
  "$image" gs_simulation.py \
  --model_path /model \
  --output_path /output \
  --config /config/sponge.json \
  --render_img \
  --compile_video \
  --output_ply

docker run --rm \
  -v "$simulation_dir:/output" \
  --entrypoint ffmpeg \
  "$image" \
  -framerate 30 \
  -i /output/%04d.png \
  -c:v libx264 \
  -pix_fmt yuv420p \
  -y /output/output_30fps.mp4

docker run --rm \
  -v "$root_dir/outputs/physgaussian:/data" \
  --entrypoint chown \
  "$image" -R "$(id -u):$(id -g)" /data

echo "3DGS model: $model_dir"
echo "MPM video: $simulation_dir/output_30fps.mp4"

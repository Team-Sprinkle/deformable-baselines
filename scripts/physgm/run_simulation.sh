#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="$root_dir/outputs/physgm"
source_copy="$run_root/source"
cache_dir="$run_root/cache"
scene_name="${PHYSGM_SCENE:-cake}"
scene_dir="$run_root/results/$scene_name"
gpu_index="${PHYSGM_GPU:-1}"

if [[ ! -f "$scene_dir/point_clouds.ply" ]]; then
    echo "missing $scene_dir/point_clouds.ply; run run_example.sh first" >&2
    exit 1
fi
if [[ ! -f "$scene_dir/sim_config_merged.json" ]]; then
    echo "missing $scene_dir/sim_config_merged.json; rerun run_example.sh" >&2
    exit 1
fi

mkdir -p "$cache_dir"

docker run --rm --gpus "device=$gpu_index" --shm-size=8g \
    -e PYTHONPATH=/workspace/PhysGM/gaussian-splatting:/workspace/PhysGM \
    -e XDG_CACHE_HOME=/workspace/cache \
    -v "$source_copy:/workspace/PhysGM:ro" \
    -v "$scene_dir:/workspace/scene" \
    -v "$cache_dir:/workspace/cache" \
    -w /workspace/PhysGM \
    --entrypoint python3 \
    deformable-physgm:cu128 \
    gs_simulation.py \
      --model_path /workspace/scene \
      --output_path /workspace/scene/simulation \
      --config /workspace/scene/sim_config_merged.json \
      --render_img \
      --compile_video \
      --white_bg

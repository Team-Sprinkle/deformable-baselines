#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="$root_dir/outputs/physgm_training"
source_copy="$run_root/source"
output_dir="$run_root/smoke"
cache_dir="$run_root/cache"
checkpoint="$root_dir/PhysGM/checkpoints/checkpoint.pt"
image_name="${PHYSGM_TRAIN_IMAGE:-deformable-physgm:a10}"
gpu_index="${PHYSGM_GPU:-0}"

if [[ ! -f "$checkpoint" ]]; then
    echo "Missing checkpoint: $checkpoint" >&2
    exit 1
fi

if ! docker image inspect "$image_name" >/dev/null 2>&1; then
    echo "Missing Docker image: $image_name" >&2
    echo "Build it with: docker build -t $image_name -f docker/physgm/Dockerfile.a10 docker/physgm" >&2
    exit 1
fi

mkdir -p "$run_root" "$output_dir" "$cache_dir"
rm -rf "$source_copy"
mkdir -p "$source_copy"
tar -C "$root_dir/PhysGM" \
    --exclude='./checkpoints' \
    --exclude='./results' \
    --exclude='./outputs' \
    --exclude='./.git' \
    -cf - . | tar -C "$source_copy" -xf -
patch -d "$source_copy" -p1 < "$root_dir/scripts/physgm/turing-offline.patch"
cp "$root_dir/scripts/physgm/smoke_physical.json" "$source_copy/example_data/cake/physical.json"

docker run --rm --gpus "device=$gpu_index" --shm-size=8g \
    --user "$(id -u):$(id -g)" \
    --network none \
    -e PHYSGM_OFFLINE_DINOV3=1 \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONPATH=/workspace/PhysGM \
    -v "$source_copy:/workspace/PhysGM:ro" \
    -v "$checkpoint:/workspace/checkpoints/checkpoint.pt:ro" \
    -v "$root_dir/configs/physgm/train_a10_smoke.yaml:/workspace/config/train.yaml:ro" \
    -v "$root_dir/scripts/physgm/train_a10.py:/workspace/train_a10.py:ro" \
    -v "$output_dir:/workspace/output" \
    -v "$cache_dir:/workspace/cache" \
    -w /workspace/PhysGM \
    --entrypoint python3 \
    "$image_name" \
    /workspace/train_a10.py \
      --config /workspace/config/train.yaml \
      --checkpoint /workspace/checkpoints/checkpoint.pt \
      --output-dir /workspace/output \
      --max-steps 1 \
      --train-scope heads

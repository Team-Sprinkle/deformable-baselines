#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="$root_dir/outputs/physgm_training"
source_copy="$run_root/source-unified"
cache_dir="$run_root/cache"
checkpoint="$root_dir/PhysGM/checkpoints/checkpoint.pt"
data_root="${DEFORMABLE_DATA_ROOT:-/home/ubuntu/data/deformable-baselines}"
image_name="${PHYSGM_TRAIN_IMAGE:-deformable-physgm:a10}"
gpu_index="${PHYSGM_GPU:-0}"

for required in \
    "$checkpoint" \
    "$data_root/physassets/physassets-scenes.txt" \
    "$data_root/empm/extracted" \
    "$data_root/deform360_prepared_1pct"; do
    if [[ ! -e "$required" ]]; then
        echo "Missing required input: $required" >&2
        exit 1
    fi
done

mkdir -p "$run_root" "$cache_dir"
rm -rf "$source_copy"
mkdir -p "$source_copy"
tar -C "$root_dir/PhysGM" \
    --exclude='./checkpoints' \
    --exclude='./results' \
    --exclude='./outputs' \
    --exclude='./.git' \
    -cf - . | tar -C "$source_copy" -xf -
patch -d "$source_copy" -p1 < "$root_dir/scripts/physgm/turing-offline.patch"

docker run --rm --gpus "device=$gpu_index" --shm-size=8g \
    --user "$(id -u):$(id -g)" \
    --network none \
    -e PHYSGM_OFFLINE_DINOV3=1 \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONPATH=/workspace/repo:/workspace/repo/Deform360:/workspace/PhysGM \
    -v "$source_copy:/workspace/PhysGM:ro" \
    -v "$root_dir:/workspace/repo:ro" \
    -v "$checkpoint:/workspace/checkpoints/checkpoint.pt:ro" \
    -v "$root_dir/configs/physgm/train_a10_smoke.yaml:/workspace/config/train.yaml:ro" \
    -v "$data_root:$data_root:ro" \
    -v "$cache_dir:/workspace/cache" \
    -w /workspace/repo \
    --entrypoint python3 \
    "$image_name" \
    /workspace/repo/scripts/physgm/smoke_unified_wrapper.py \
      --physgm-root /workspace/PhysGM \
      --config /workspace/config/train.yaml \
      --checkpoint /workspace/checkpoints/checkpoint.pt \
      --physassets-list "$data_root/physassets/physassets-scenes.txt" \
      --empm-root "$data_root/empm/extracted" \
      --deform360-root "$data_root/deform360_prepared_1pct"

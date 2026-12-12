#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="$root_dir/outputs/physgm"
source_copy="$run_root/source"
cache_dir="$run_root/cache"
gpu_index="${PHYSGM_GPU:-1}"

mkdir -p "$run_root" "$cache_dir"
rm -rf "$source_copy"
mkdir -p "$source_copy"

# Copy only the small tracked source tree. Checkpoints and generated outputs are
# mounted separately and never duplicated into the compatibility worktree.
tar -C "$root_dir/PhysGM" \
    --exclude='./checkpoints' \
    --exclude='./results' \
    --exclude='./outputs' \
    --exclude='./.git' \
    -cf - . | tar -C "$source_copy" -xf -
patch -d "$source_copy" -p1 < "$root_dir/scripts/physgm/turing-offline.patch"

docker run --rm --gpus "device=$gpu_index" --shm-size=8g \
    -e PHYSGM_OFFLINE_DINOV3=1 \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONPATH=/workspace/PhysGM/gaussian-splatting:/workspace/PhysGM \
    -v "$source_copy:/workspace/PhysGM:ro" \
    -v "$root_dir/PhysGM/checkpoints:/workspace/checkpoints:ro" \
    -v "$run_root/results:/workspace/results" \
    -v "$cache_dir:/workspace/cache" \
    -v "$root_dir/scripts/physgm/infer_only.py:/workspace/infer_only.py:ro" \
    -w /workspace/PhysGM \
    --entrypoint python3 \
    deformable-physgm:cu128 \
    /workspace/infer_only.py \
      --config configs/infer.yaml \
      --checkpoint /workspace/checkpoints/checkpoint.pt \
      --output-dir /workspace/results \
      --scene-name cake \
      --template-config configs/physical/down_template.json \
      --amp-dtype fp16

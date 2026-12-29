#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="$root_dir/outputs/physgm_training"
source_copy="$run_root/source-empm"
cache_dir="$run_root/cache"
data_root="${DEFORMABLE_DATA_ROOT:-/home/ubuntu/data/deformable-baselines}"
image_name="${PHYSGM_EMPM_IMAGE:-deformable-physgm-empm:a10}"
gpu_index="${PHYSGM_GPU:-0}"

mkdir -p "$run_root" "$cache_dir"
mkdir -p "$source_copy"
if [[ -f "$root_dir/PhysGM/model/physgm.py" ]]; then
    rm -rf "$source_copy"
    mkdir -p "$source_copy"
    tar -C "$root_dir/PhysGM" \
        --exclude='./checkpoints' --exclude='./results' --exclude='./outputs' \
        --exclude='./.git' -cf - . | tar -C "$source_copy" -xf -
    patch -d "$source_copy" -p1 < "$root_dir/scripts/physgm/turing-offline.patch"
fi

docker run --rm --gpus "device=$gpu_index" --shm-size=8g \
    --user "$(id -u):$(id -g)" --network none \
    -e PHYSGM_OFFLINE_DINOV3=1 -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-}" \
    -e DEFORMABLE_REPO_ROOT=/workspace/repo \
    -e DEFORMABLE_DATA_ROOT="$data_root" \
    -e PYTHONPATH=/workspace/repo:/workspace/repo/Deform360:/workspace/PhysGM \
    -v "$source_copy:/workspace/PhysGM:ro" \
    -v "$root_dir:/workspace/repo" \
    -v "$data_root:$data_root:ro" \
    -v "$cache_dir:/workspace/cache" \
    -w /workspace/repo --entrypoint python3 "$image_name" \
    ${JOINT_TRAINING_ENTRY:--m joint_training.main} "$@"

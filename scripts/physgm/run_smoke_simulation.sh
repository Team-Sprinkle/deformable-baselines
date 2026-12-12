#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="$root_dir/outputs/physgm"
gpu_index="${PHYSGM_GPU:-1}"

docker run --rm \
    -v "$run_root/results:/workspace/results" \
    -v "$root_dir/scripts/physgm/prepare_smoke.py:/workspace/prepare_smoke.py:ro" \
    --entrypoint python3 \
    deformable-physgm:cu128 \
    /workspace/prepare_smoke.py \
      --source-scene /workspace/results/cake \
      --output-scene /workspace/results/cake_smoke \
      --max-gaussians 50000 \
      --frames 50 \
      --frame-dt 0.04

PHYSGM_GPU="$gpu_index" PHYSGM_SCENE=cake_smoke \
    bash "$root_dir/scripts/physgm/run_simulation.sh"

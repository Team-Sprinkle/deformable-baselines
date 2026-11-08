#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root_dir"
mkdir -p logs data/empm outputs/empm/cache

build=0
for option in "$@"; do
  case "$option" in
    --build) build=1 ;;
    *) echo "Usage: $0 [--build]" >&2; exit 2 ;;
  esac
done

build_image() {
  local tag="$1" dockerfile="$2" log="$3"
  if (( build )) || ! docker image inspect "$tag" >/dev/null 2>&1; then
    echo "Building $tag"
    docker build -t "$tag" -f "$dockerfile" . > "logs/$log" 2>&1
  fi
}
build_image deformable-empm:dev-cu128 docker/empm/Dockerfile.dev empm_dev_build.log
build_image deformable-empm:pipeline-cu128 docker/empm/Dockerfile.pipeline empm_pipeline_build.log
build_image deformable-empm:followup-cu128 docker/empm/Dockerfile.followup empm_followup_build.log

run_step() {
  local name="$1"
  shift
  echo "Running $name"
  flock -w 3600 /tmp/deformable-baselines-gpu.lock "$@" > "logs/$name.log" 2>&1
  echo "PASS $name"
}

image=deformable-empm:followup-cu128
run_step empm_followup_check docker run --rm --gpus all --shm-size=2g \
  -e PYTHONPATH=/workspace/empm -e WARP_CACHE_PATH=/workspace/cache/warp \
  -v "$root_dir/empm:/workspace/empm:ro" \
  -v "$root_dir/outputs/empm:/workspace/outputs" \
  -v "$root_dir/outputs/empm/cache:/workspace/cache" \
  -v "$root_dir/scripts/empm/followup_check.py:/workspace/followup_check.py:ro" \
  "$image" python3.10 /workspace/followup_check.py

run_step empm_followup_trainer_import_dummy docker run --rm --gpus all --shm-size=2g \
  -e PYTHONPATH=/workspace/empm -e PYNPUT_BACKEND=dummy \
  -v "$root_dir/empm:/workspace/empm:ro" -w /workspace/empm \
  "$image" python3.10 -c \
  'from phys_sim import InvPhyTrainerWarpMPM; print("OFFICIAL_TRAINER_IMPORT_PASS")'

run_step empm_followup_extensions docker run --rm --gpus all \
  -v "$root_dir/scripts/empm/extensions_smoke.py:/workspace/extensions_smoke.py:ro" \
  "$image" python3.10 /workspace/extensions_smoke.py

run_step empm_followup_mpm docker run --rm --gpus all --shm-size=2g \
  -e PYTHONPATH=/workspace/empm -e WARP_CACHE_PATH=/workspace/cache/warp \
  -v "$root_dir/empm:/workspace/empm:ro" \
  -v "$root_dir/outputs/empm:/workspace/outputs" \
  -v "$root_dir/data/empm:/workspace/data" \
  -v "$root_dir/outputs/empm/cache:/workspace/cache" \
  -v "$root_dir/scripts/empm/smoke.py:/workspace/smoke.py:ro" \
  "$image" python3.10 /workspace/smoke.py

echo "PASS: EMPM environment and synthetic GPU checks; official sample remains unavailable"

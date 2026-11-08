#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$root_dir/logs"
with_pytorch3d=0
for option in "$@"; do
  case "$option" in
    --with-pytorch3d) with_pytorch3d=1 ;;
    *) echo "Usage: $0 [--with-pytorch3d]" >&2; exit 2 ;;
  esac
done
sample="$root_dir/data/soma/soma_data_sample/cloth_lift/left_lift_1/scene_info.json"
if [[ ! -f "$sample" ]]; then
  echo "Missing SoMA sample: $sample" >&2
  echo "See scripts/soma/README.md for the official download and extraction steps." >&2
  exit 1
fi
if ! docker image inspect deformable-empm:dev-cu128 >/dev/null 2>&1; then
  docker build -t deformable-empm:dev-cu128 \
    -f "$root_dir/docker/empm/Dockerfile.dev" "$root_dir" \
    > "$root_dir/logs/soma_dev_build.log" 2>&1
fi
image=deformable-soma:repro-cu128
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build -t "$image" -f "$root_dir/docker/soma/Dockerfile" "$root_dir" \
    > "$root_dir/logs/soma_multistage_build.log" 2>&1
fi
common=(--rm -v "$root_dir/data/soma/soma_data_sample:/workspace/data_soma_sample:ro"
  -w /workspace)

docker run "${common[@]}" "$image" python3.10 -c \
  'from mmcv import Config; import mmgs.models; import dgl; import mmcv; print("model imports", mmcv.__version__, dgl.__version__); [print(p, Config.fromfile(p).model.type) for p in ("/workspace/SoMA/configs/SoMA/cloth_lift_stage1.py", "/workspace/SoMA/configs/SoMA/cloth_lift_stage2.py")]'
docker run "${common[@]}" -v "$root_dir/scripts/soma/check_sample_batch.py:/workspace/check.py:ro" \
  "$image" python3.10 /workspace/check.py

for check in check_existing_extensions.py check_mmcv_ops.py check_dgl_ops.py; do
  flock -w 3600 /tmp/deformable-baselines-gpu.lock docker run --gpus all \
    "${common[@]}" -v "$root_dir/scripts/soma/$check:/workspace/check.py:ro" \
    "$image" python3.10 /workspace/check.py
done

for check in check_forward.py check_train_step.py; do
  log="$root_dir/logs/soma_${check%.py}_repro.log"
  flock -w 3600 /tmp/deformable-baselines-gpu.lock timeout 180 docker run --gpus all \
    "${common[@]}" -v "$root_dir/scripts/soma/$check:/workspace/check.py:ro" \
    "$image" python3.10 /workspace/check.py > "$log" 2>&1
  tail -1 "$log"
done

if (( with_pytorch3d )); then
  pytorch3d_image=deformable-soma:pytorch3d-probe-repro-cu128
  if ! docker image inspect "$pytorch3d_image" >/dev/null 2>&1; then
    docker build --target pytorch3d-probe -t "$pytorch3d_image" \
      -f "$root_dir/docker/soma/Dockerfile" "$root_dir" \
      > "$root_dir/logs/soma_pytorch3d_probe_build.log" 2>&1
  fi
  flock -w 3600 /tmp/deformable-baselines-gpu.lock docker run --gpus all \
    "${common[@]}" -v "$root_dir/scripts/soma/check_pytorch3d.py:/workspace/check.py:ro" \
    "$pytorch3d_image" python3.10 /workspace/check.py
fi

for stage in stage1 stage2; do
  log="$root_dir/logs/soma_model_init_${stage}_repro.log"
  flock -w 3600 /tmp/deformable-baselines-gpu.lock docker run --gpus all \
    "${common[@]}" -v "$root_dir/scripts/soma/check_model_init.py:/workspace/check.py:ro" \
    "$image" python3.10 /workspace/check.py "$stage" > "$log" 2>&1
  tail -1 "$log"
done

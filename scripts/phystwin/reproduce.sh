#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root_dir"
mkdir -p logs outputs/phystwin/cache

# One entrypoint for released-output metrics and bounded training checks.
# --fetch downloads selected released assets; --build rebuilds pinned images.
fetch=0
build=0
force=0
for option in "$@"; do
  case "$option" in
    --fetch) fetch=1 ;;
    --build) build=1 ;;
    --force) force=1 ;;
    *) echo "Usage: $0 [--fetch] [--build] [--force]" >&2; exit 2 ;;
  esac
done

fetch_rope_sample() (
extractor="$root_dir/scripts/phystwin/remote_zip.py"
destination="$root_dir/data/phystwin"
base_url='https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main'

python3 "$extractor" "$base_url/data.zip" \
  --name data/different_types/single_lift_rope/calibrate.pkl \
  --name data/different_types/single_lift_rope/metadata.json \
  --name data/different_types/single_lift_rope/final_data.pkl \
  --name data/different_types/single_lift_rope/split.json \
  --extract-to "$destination"
python3 "$extractor" "$base_url/experiments.zip" \
  --name experiments/single_lift_rope/train/best_199.pth \
  --extract-to "$destination"
python3 "$extractor" "$base_url/experiments_optimization.zip" \
  --name experiments_optimization/single_lift_rope/optimal_params.pkl \
  --extract-to "$destination"
python3 "$extractor" "$base_url/gaussian_output.zip" \
  --name 'gaussian_output/single_lift_rope/init=hybrid_iso=True_ldepth=0.001_lnormal=0.0_laniso_0.0_lseg=1.0/point_cloud/iteration_10000/point_cloud.ply' \
  --extract-to "$destination"
)

fetch_verification_data() (
extractor="$root_dir/scripts/phystwin/remote_zip.py"
destination="$root_dir/data/phystwin"
base_url='https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main'
model='init=hybrid_iso=True_ldepth=0.001_lnormal=0.0_laniso_0.0_lseg=1.0'

fetch_rope_sample

# Original rope observations, annotations, and dynamic-render camera inputs.
python3 "$extractor" "$base_url/data.zip" \
  --prefix data/different_types/single_lift_rope/ --extract-to "$destination"
python3 "$extractor" "$base_url/data.zip" \
  --prefix data/gaussian_data/single_lift_rope/ --extract-to "$destination"
python3 "$extractor" "$base_url/data.zip" \
  --prefix data/different_types_human_mask/single_lift_rope/ --extract-to "$destination"
python3 "$extractor" "$base_url/experiments.zip" \
  --name experiments/single_lift_rope/inference.pkl --extract-to "$destination"
python3 "$extractor" "$base_url/gaussian_output.zip" \
  --name "gaussian_output/single_lift_rope/$model/cfg_args" \
  --name "gaussian_output/single_lift_rope/$model/cameras.json" \
  --extract-to "$destination"

# Released 3D outputs and annotations for the paper's 22 scenarios.
python3 "$extractor" "$base_url/data.zip" \
  --prefix data/different_types/ \
  --basename final_data.pkl --basename split.json --basename gt_track_3d.pkl \
  --extract-to "$destination"
python3 "$extractor" "$base_url/experiments.zip" \
  --prefix experiments/ --basename inference.pkl --extract-to "$destination"
)

fetch_paper2d() (
base_url='https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main'
python3 "$root_dir/scripts/phystwin/remote_zip.py" "$base_url/data.zip" \
  --names-file "$root_dir/scripts/phystwin/paper2d_data_members.txt" \
  --skip-existing --read-ahead-mb 8 --extract-to "$root_dir/data/phystwin"
python3 "$root_dir/scripts/phystwin/remote_zip.py" "$base_url/gaussian_output.zip" \
  --names-file "$root_dir/scripts/phystwin/paper2d_cfg_members.txt" \
  --skip-existing --extract-to "$root_dir/data/phystwin"
python3 "$root_dir/scripts/phystwin/remote_zip.py" "$base_url/gaussian_output.zip" \
  --names-file "$root_dir/scripts/phystwin/paper2d_gaussian_members.txt" \
  --skip-existing --extract-to "$root_dir/data/phystwin"
)

run_smoke() (
docker run --rm --gpus all \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/scripts/phystwin/smoke.py:/workspace/smoke.py:ro" \
  -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
  -e WARP_CACHE_PATH=/workspace/cache/warp \
  deformable-phystwin:cu128 python3.10 /workspace/smoke.py
)

run_rollout() (
docker run --rm --gpus all --shm-size=2g \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/scripts/phystwin/sample_step.py:/workspace/sample_step.py:ro" \
  -v "$root_dir/scripts/phystwin/rollout.py:/workspace/rollout.py:ro" \
  -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
  -e PYTHONPATH=/workspace/PhysTwin \
  -e WARP_CACHE_PATH=/workspace/cache/warp \
  -e PHYSTWIN_SUBSTEPS=667 \
  deformable-phystwin:inference-cu128 python3.10 /workspace/rollout.py
)

run_evaluate_rope_3d() (
docker run --rm --gpus all \
  -w /workspace/outputs \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/scripts/phystwin/evaluate_rope_3d.py:/workspace/evaluate_rope_3d.py:ro" \
  -e PYTHONPATH=/workspace/PhysTwin \
  deformable-phystwin:inference-cu128 python3.10 /workspace/evaluate_rope_3d.py
)

run_render_smoke() (
docker run --rm --gpus all --shm-size=2g \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
  -v "$root_dir/scripts/phystwin/render_smoke.py:/workspace/render_smoke.py:ro" \
  -e PYTHONPATH=/workspace/PhysTwin \
  -e TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions \
  -e PHYSTWIN_GSPLAT="${PHYSTWIN_GSPLAT:-0}" \
  deformable-phystwin:inference-cu128 python3.10 /workspace/render_smoke.py
)

run_dynamic_render() (
scene_model='init=hybrid_iso=True_ldepth=0.001_lnormal=0.0_laniso_0.0_lseg=1.0'
mkdir -p "$root_dir/outputs/phystwin/working"
if [[ ! -f "$root_dir/outputs/phystwin/working/single_lift_rope/camera_meta.pkl" ]]; then
  cp -a "$root_dir/data/phystwin/data/gaussian_data/single_lift_rope" \
    "$root_dir/outputs/phystwin/working/single_lift_rope"
fi
docker run --rm --gpus all --shm-size=4g \
  -w /workspace/outputs \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/data/phystwin/experiments:/workspace/outputs/experiments:ro" \
  -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
  -e PYTHONPATH=/workspace/PhysTwin \
  -e TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions \
  deformable-phystwin:inference-cu128 \
  python3.10 /workspace/PhysTwin/gs_render_dynamics.py \
    -s /workspace/outputs/working/single_lift_rope \
    -m "/workspace/sample/gaussian_output/single_lift_rope/$scene_model" \
    --name single_lift_rope \
    --output_dir /workspace/outputs/gaussian_output_dynamic_local
)

run_evaluate_all_3d() (
docker run --rm --gpus all --shm-size=4g \
  -w /workspace/outputs \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/scripts/phystwin/evaluate_all_3d.py:/workspace/evaluate_all_3d.py:ro" \
  -e PYTHONPATH=/workspace/PhysTwin \
  deformable-phystwin:inference-cu128 python3.10 /workspace/evaluate_all_3d.py
)

run_official_all_3d() (
for evaluator in evaluate_chamfer.py evaluate_track.py; do
  docker run --rm --gpus all --shm-size=4g \
    -w /workspace/outputs \
    -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
    -v "$root_dir/data/phystwin/data/different_types:/workspace/outputs/data/different_types:ro" \
    -v "$root_dir/data/phystwin/experiments:/workspace/outputs/experiments:ro" \
    -v "$root_dir/outputs/phystwin:/workspace/outputs" \
    -e PYTHONPATH=/workspace/PhysTwin \
    deformable-phystwin:inference-cu128 \
    python3.10 "/workspace/PhysTwin/$evaluator"
done
)

run_paper2d_case() (
case_name="${1:?Usage: reproduce.sh [--fetch] [--build] [--force]}"
if ! rg -q "^${case_name}," "$root_dir/PhysTwin/data_config.csv"; then
  echo "Case is not in the paper's 22-scene list: $case_name" >&2
  exit 2
fi
source_dir="$root_dir/data/phystwin/data/gaussian_data/$case_name"
working_dir="$root_dir/outputs/phystwin/working/$case_name"
model='init=hybrid_iso=True_ldepth=0.001_lnormal=0.0_laniso_0.0_lseg=1.0'
checkpoint="$root_dir/data/phystwin/gaussian_output/$case_name/$model/point_cloud/iteration_10000/point_cloud.ply"
inference="$root_dir/data/phystwin/experiments/$case_name/inference.pkl"
for input in "$source_dir/camera_meta.pkl" "$checkpoint" "$inference"; do
  if [[ ! -f "$input" ]]; then
    echo "Missing input: $input" >&2
    exit 1
  fi
done
mkdir -p "$root_dir/outputs/phystwin/working" "$root_dir/outputs/phystwin/cache"
if [[ ! -f "$working_dir/camera_meta.pkl" ]]; then
  cp -a "$source_dir" "$working_dir"
fi
flock -w 3600 /tmp/deformable-baselines-gpu.lock \
  docker run --rm --gpus all --shm-size=4g \
    -w /workspace/outputs \
    -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
    -v "$root_dir/data/phystwin:/workspace/sample:ro" \
    -v "$root_dir/outputs/phystwin:/workspace/outputs" \
    -v "$root_dir/data/phystwin/experiments:/workspace/outputs/experiments:ro" \
    -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
    -e PYTHONPATH=/workspace/PhysTwin \
    -e TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions \
    deformable-phystwin:inference-cu128 \
    python3.10 /workspace/PhysTwin/gs_render_dynamics.py \
      -s "/workspace/outputs/working/$case_name" \
      -m "/workspace/sample/gaussian_output/$case_name/$model" \
      --name "$case_name" \
      --output_dir /workspace/outputs/gaussian_output_dynamic
)

run_paper2d_all() (
force="${1:-}"
if [[ -n "$force" && "$force" != "--force" ]]; then
  echo "Usage: $0 [--force]" >&2
  exit 2
fi
failures=0
case_count=0
while IFS=, read -r case_name _ || [[ -n "$case_name" ]]; do
  [[ -n "$case_name" ]] || continue
  case_count=$((case_count + 1))
  expected="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["frame_len"])' \
    "$root_dir/data/phystwin/data/different_types/$case_name/split.json")"
  rendered_dir="$root_dir/outputs/phystwin/gaussian_output_dynamic/$case_name/0"
  rendered=0
  if [[ -d "$rendered_dir" ]]; then
    rendered="$(find "$rendered_dir" -maxdepth 1 -name '*.png' | wc -l)"
  fi
  if [[ "$force" != "--force" && "$rendered" -eq "$expected" ]]; then
    echo "SKIP $case_name: $rendered/$expected frames already rendered"
    continue
  fi
  log="$root_dir/logs/phystwin_paper2d_render_${case_name}.log"
  echo "RUN $case_name ($expected frames)"
  if run_paper2d_case "$case_name" > "$log" 2>&1; then
    rendered="$(find "$rendered_dir" -maxdepth 1 -name '*.png' | wc -l)"
    if [[ "$rendered" -eq "$expected" ]]; then
      echo "PASS $case_name: $rendered frames"
    else
      echo "FAIL $case_name: rendered $rendered/$expected frames; see $log" >&2
      failures=$((failures + 1))
    fi
  else
    echo "FAIL $case_name: renderer exited nonzero; see $log" >&2
    failures=$((failures + 1))
  fi
done < "$root_dir/PhysTwin/data_config.csv"
if [[ "$case_count" -ne 22 ]]; then
  echo "Expected 22 scenes in data_config.csv, found $case_count" >&2
  exit 1
fi
if (( failures )); then
  echo "$failures scene(s) failed" >&2
  exit 1
fi
echo "PASS: all $case_count scenes have complete view-0 render sequences"
)

run_paper2d_evaluation() (
docker run --rm \
  -w /workspace/outputs \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/outputs/phystwin:/workspace/outputs" \
  -v "$root_dir/scripts/phystwin/prepare_paper2d_eval.py:/workspace/prepare_paper2d_eval.py:ro" \
  deformable-phystwin:inference-cu128 \
  python3.10 /workspace/prepare_paper2d_eval.py
flock -w 3600 /tmp/deformable-baselines-gpu.lock \
  docker run --rm --gpus all --shm-size=2g \
    -w /workspace/outputs \
    -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
    -v "$root_dir/data/phystwin:/workspace/sample:ro" \
    -v "$root_dir/outputs/phystwin:/workspace/outputs" \
    -v "$root_dir/outputs/phystwin/cache/torch:/root/.cache/torch" \
    -e PYTHONPATH=/workspace/PhysTwin \
    deformable-phystwin:inference-cu128 \
    python3.10 /workspace/PhysTwin/gaussian_splatting/evaluate_render.py
)

run_raw_pcd_smoke() (
docker run --rm --shm-size=2g \
  -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
  -v "$root_dir/data/phystwin:/workspace/sample:ro" \
  -v "$root_dir/scripts/phystwin/raw_pcd_smoke.py:/workspace/raw_pcd_smoke.py:ro" \
  deformable-phystwin:inference-cu128 \
  python3.10 /workspace/raw_pcd_smoke.py
)

run_training_stage_smoke() (
stage="${1:?Internal: cma|gradient}"
if [[ "$stage" != "cma" && "$stage" != "gradient" ]]; then
  echo "Expected cma or gradient" >&2
  exit 2
fi
mkdir -p "$root_dir/outputs/phystwin/training_smoke"
flock -w 3600 /tmp/deformable-baselines-gpu.lock \
  docker run --rm --gpus all --shm-size=4g \
    -w /workspace/outputs/training_smoke \
    -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
    -v "$root_dir/data/phystwin:/workspace/sample:ro" \
    -v "$root_dir/outputs/phystwin:/workspace/outputs" \
    -v "$root_dir/scripts/phystwin/training_stage_smoke.py:/workspace/training_stage_smoke.py:ro" \
    -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
    -e PYTHONPATH=/workspace/PhysTwin \
    -e TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions \
    -e WANDB_MODE=disabled \
    deformable-phystwin:inference-cu128 \
    python3.10 /workspace/training_stage_smoke.py "$stage"
)

run_gaussian_training_smoke() (
source_dir="$root_dir/data/phystwin/data/gaussian_data/single_lift_rope"
working_dir="$root_dir/outputs/phystwin/working/gaussian_training_rope"
output_dir="$root_dir/outputs/phystwin/training_smoke/gaussian_rope"
if [[ ! -f "$source_dir/observation.ply" ]]; then
  echo "Missing original Gaussian observation: $source_dir/observation.ply" >&2
  exit 1
fi
mkdir -p "$(dirname "$working_dir")" "$output_dir"
if [[ ! -f "$working_dir/camera_meta.pkl" ]]; then
  cp -a "$source_dir" "$working_dir"
fi
flock -w 3600 /tmp/deformable-baselines-gpu.lock \
  docker run --rm --gpus all --shm-size=4g \
    -w /workspace/PhysTwin \
    -v "$root_dir/PhysTwin:/workspace/PhysTwin:ro" \
    -v "$root_dir/outputs/phystwin:/workspace/outputs" \
    -v "$root_dir/outputs/phystwin/cache:/workspace/cache" \
    -e PYTHONPATH=/workspace/PhysTwin \
    -e TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions \
    deformable-phystwin:inference-cu128 \
    python3.10 /workspace/PhysTwin/gs_train.py \
      -s /workspace/outputs/working/gaussian_training_rope \
      -m /workspace/outputs/training_smoke/gaussian_rope \
      --gs_init_opt hybrid --isotropic --use_masks \
      --iterations 2 --save_iterations 2 --disable_viewer
test -f "$output_dir/point_cloud/iteration_2/point_cloud.ply"
echo "PASS: bounded Gaussian training produced iteration_2 point cloud"
)

run_step() {
  local name="$1"
  shift
  echo "Running $name"
  "$@" > "logs/phystwin_verification_${name}.log" 2>&1
  echo "PASS $name"
}

if (( fetch )); then
  fetch_verification_data > logs/phystwin_verification_fetch.log 2>&1
  fetch_paper2d > logs/phystwin_paper2d_replay_fetch.log 2>&1
fi

if (( build )); then
  docker build -t deformable-empm:cu128 -f docker/empm/Dockerfile . > logs/phystwin_base_build.log 2>&1
  docker build -t deformable-empm:dev-cu128 -f docker/empm/Dockerfile.dev . > logs/phystwin_dev_build.log 2>&1
  docker build -t deformable-empm:pipeline-cu128 -f docker/empm/Dockerfile.pipeline . > logs/phystwin_pipeline_build.log 2>&1
  docker build -t deformable-phystwin:cu128 -f docker/phystwin/Dockerfile . > logs/phystwin_build.log 2>&1
  docker build -t deformable-phystwin:inference-cu128 -f docker/phystwin/Dockerfile.inference . > logs/phystwin_inference_build.log 2>&1
fi

docker image inspect deformable-phystwin:inference-cu128 >/dev/null || {
  echo "PhysTwin image missing; rerun with --build" >&2; exit 1;
}
for needed in \
  data/phystwin/data/different_types/single_lift_rope/gt_track_3d.pkl \
  data/phystwin/data/gaussian_data/single_lift_rope/camera_meta.pkl \
  data/phystwin/data/different_types_human_mask/single_lift_rope/mask/0/0/0.png \
  data/phystwin/experiments/single_lift_rope/inference.pkl; do
  if [[ ! -f "$needed" ]]; then
    echo "Missing $needed; rerun with --fetch" >&2; exit 1
  fi
done
sha256sum -c scripts/phystwin/sample.sha256 > logs/phystwin_verification_checksums.log
sha256sum -c scripts/phystwin/all_3d.sha256 >> logs/phystwin_verification_checksums.log

run_step gpu_smoke run_smoke
run_step rope_rollout run_rollout
run_step rope_3d run_evaluate_rope_3d
PHYSTWIN_GSPLAT=1 run_step static_render run_render_smoke
run_step dynamic_render run_dynamic_render
run_step all_3d run_evaluate_all_3d
run_step official_all_3d run_official_all_3d
run_step compare_official_3d python3 scripts/phystwin/check_official_3d.py

( cd data/phystwin && sha256sum --quiet -c "$root_dir/scripts/phystwin/paper2d_inputs.sha256" )
echo "PASS: released 2D inputs match recorded SHA-256 values"
if (( force )); then
  run_paper2d_all --force > logs/phystwin_paper2d_replay_render.log 2>&1
else
  run_paper2d_all > logs/phystwin_paper2d_replay_render.log 2>&1
fi
metrics=outputs/phystwin/results/output_dynamic.txt
rendered_any=0
if grep -q '^RUN ' logs/phystwin_paper2d_replay_render.log; then
  rendered_any=1
fi
if (( force || rendered_any )) || ! python3 scripts/phystwin/validate_paper2d_metrics.py "$metrics"; then
  run_paper2d_evaluation > logs/phystwin_paper2d_replay_eval.log 2>&1
fi
python3 scripts/phystwin/validate_paper2d_metrics.py "$metrics"
python3 scripts/phystwin/export_paper2d_metrics.py
run_raw_pcd_smoke > logs/phystwin_replay_raw_pcd.log 2>&1
run_training_stage_smoke cma > logs/phystwin_replay_cma.log 2>&1
run_training_stage_smoke gradient > logs/phystwin_replay_gradient.log 2>&1
run_gaussian_training_smoke > logs/phystwin_replay_gaussian.log 2>&1
echo "PASS: 22-scene released-output metrics and bounded training-stage checks"
echo "NOTE: raw point-cloud comparison is diagnostic; see logs/phystwin_replay_raw_pcd.log"

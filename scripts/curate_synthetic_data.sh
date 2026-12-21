#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
output_root=${CURATION_OUTPUT_ROOT:-"$root_dir/generated_data"}
static_image=${STATIC_DATA_IMAGE:-deformable-static-data}
dynamic_image=${SYNTHETIC_DATA_IMAGE:-deformable-synthetic-data}

run_static=false
run_dynamic=false
smoke=false
overwrite=false

usage() {
  cat <<'EOF'
Usage: bash scripts/curate_synthetic_data.sh [--all|--static|--dynamic] [--smoke] [--overwrite]

Creates the two repository-owned synthetic data examples:
  --static   procedural sponge multi-view data for 3DGS/PhysGaussian
  --dynamic  three-view cloth deformation data in the PhysTwin/EMPM raw layout
  --all      both datasets (default)

Environment:
  CURATION_OUTPUT_ROOT  output root (default: <repo>/generated_data)
  STATIC_DATA_IMAGE     static Blender Docker image tag
  SYNTHETIC_DATA_IMAGE  dynamic Blender Docker image tag

Completed datasets are skipped. Use --overwrite to replace an existing output.
--smoke reduces views, frames, and resolution for a fast pipeline check.
EOF
}

while (($#)); do
  case "$1" in
    --all)
      run_static=true
      run_dynamic=true
      ;;
    --static)
      run_static=true
      ;;
    --dynamic)
      run_dynamic=true
      ;;
    --smoke)
      smoke=true
      ;;
    --overwrite)
      overwrite=true
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$run_static" == false && "$run_dynamic" == false ]]; then
  run_static=true
  run_dynamic=true
fi

mkdir -p "$output_root"
output_root=$(cd "$output_root" && pwd -P)
docker_user_args=(--user "$(id -u):$(id -g)" -e HOME=/tmp)

if [[ "$run_static" == true ]]; then
  static_name=sponge
  if [[ "$smoke" == true ]]; then
    static_name=sponge_smoke
  fi
  static_output="$output_root/physgaussian/$static_name"
  asset_output="$output_root/assets"

  if [[ -f "$static_output/validation_report.json" && "$overwrite" == false ]]; then
    echo "[curation] static dataset already validated; skipping: $static_output"
  else
    docker build -t "$static_image" -f "$root_dir/docker/static_data/Dockerfile" "$root_dir"
    mkdir -p "$asset_output"

    if [[ ! -f "$asset_output/sponge.blend" || "$overwrite" == true ]]; then
      docker run --rm "${docker_user_args[@]}" \
        -v "$root_dir:/workspace:ro" \
        -v "$output_root:/output" \
        --entrypoint /usr/bin/blender \
        "$static_image" \
        --background --factory-startup --python-exit-code 1 \
        --python /workspace/scripts/static_data/generate_example_assets.py -- \
        --output /output/assets --only sponge
    fi

    static_args=(
      --asset /output/assets/sponge.blend
      --output "/output/physgaussian/$static_name"
      --physical-size 0.20 0.12 0.06
      --with-depth
      --with-normal
    )
    if [[ "$smoke" == true ]]; then
      static_args+=(--train-views 4 --test-views 2 --resolution 128)
    else
      static_args+=(--train-views 120 --test-views 24 --resolution 800)
    fi
    if [[ "$overwrite" == true ]]; then
      static_args+=(--overwrite)
    fi

    docker run --rm "${docker_user_args[@]}" \
      -v "$root_dir:/workspace:ro" \
      -v "$output_root:/output" \
      "$static_image" "${static_args[@]}"
  fi
fi

if [[ "$run_dynamic" == true ]]; then
  dynamic_name=cloth_push_001
  if [[ "$smoke" == true ]]; then
    dynamic_name=cloth_push_smoke
  fi
  dynamic_output="$output_root/empm/$dynamic_name"

  if [[ -f "$dynamic_output/validation_report.json" && "$overwrite" == false ]]; then
    echo "[curation] dynamic dataset already validated; skipping: $dynamic_output"
  else
    docker build -t "$dynamic_image" -f "$root_dir/docker/synthetic_data/Dockerfile" "$root_dir"

    dynamic_args=(
      --output "/output/empm/$dynamic_name"
      --scenario cloth_push
      --save-blend
    )
    if [[ "$smoke" == true ]]; then
      dynamic_args+=(--frames 12 --fps 12 --width 96 --height 72)
    else
      dynamic_args+=(--frames 90 --fps 30 --width 640 --height 480)
    fi
    if [[ "$overwrite" == true ]]; then
      dynamic_args+=(--overwrite)
    fi

    docker run --rm "${docker_user_args[@]}" \
      -v "$root_dir:/workspace:ro" \
      -v "$output_root:/output" \
      "$dynamic_image" "${dynamic_args[@]}"
  fi
fi

echo "[curation] outputs: $output_root"

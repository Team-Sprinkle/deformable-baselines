#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source_dir="$root_dir/Deform360"
data_dir="$root_dir/data/deform360"
log_dir="$root_dir/logs"
image=deformable-deform360:core-py310
source_commit=d8522a4403b766aeb387510c04e89032a56fdf35

if [[ "$(git -C "$source_dir" rev-parse --show-toplevel 2>/dev/null || true)" != "$source_dir" ]]; then
  echo "Deform360 submodule is missing; run git submodule update --init --recursive -- Deform360" >&2
  exit 1
fi
actual_commit="$(git -C "$source_dir" rev-parse HEAD)"
[[ "$actual_commit" == "$source_commit" ]] || {
  echo "Expected Deform360 $source_commit, found $actual_commit" >&2
  exit 1
}
mkdir -p "$data_dir" "$log_dir"
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build -t "$image" -f "$root_dir/docker/deform360/Dockerfile" "$source_dir" \
    > "$log_dir/deform360_build.log" 2>&1
fi

common=(--rm -v "$data_dir:/workspace/data/deform360")
docker run "${common[@]}" \
  -v "$root_dir/scripts/deform360/fetch_sample.py:/workspace/fetch_sample.py:ro" \
  "$image" python /workspace/fetch_sample.py > "$log_dir/deform360_fetch.log" 2>&1
tail -1 "$log_dir/deform360_fetch.log"

raw=/workspace/data/deform360/raw/001-rope
aligned=/workspace/data/deform360/processed/001-rope
episode="$data_dir/processed/001-rope/episode_0000"
undistort_options=()
[[ -f "$episode/alignment.json" ]] && undistort_options+=(--no-overwrite)
docker run "${common[@]}" "$image" deform360-undistort \
  --object-dir "$raw" --output-dir "$aligned" --episodes 0 \
  --cameras brics-odroid-001_cam0 brics-odroid-001_cam1 \
  "${undistort_options[@]}" > "$log_dir/deform360_undistort_repro.log" 2>&1
tail -1 "$log_dir/deform360_undistort_repro.log"

tactile_options=()
[[ -f "$episode/brics-odroid_tactilel_left/synced_tactile.npy" ]] \
  && tactile_options+=(--no-overwrite)
docker run "${common[@]}" "$image" deform360-process-tactile \
  --object-dir "$raw" --aligned-dir "$aligned" --episodes 0 \
  "${tactile_options[@]}" > "$log_dir/deform360_tactile_repro.log" 2>&1
tail -5 "$log_dir/deform360_tactile_repro.log"

robot_options=()
[[ -f "$episode/robot/robot.npz" ]] && robot_options+=(--no-overwrite)
docker run "${common[@]}" "$image" deform360-annotate robot \
  --aligned-dir "$aligned" --object-dir "$raw" --episodes 0 --no-plot \
  "${robot_options[@]}" > "$log_dir/deform360_robot_repro.log" 2>&1
tail -1 "$log_dir/deform360_robot_repro.log"

docker run --rm -v "$data_dir:/workspace/data/deform360:ro" \
  -v "$root_dir/scripts/deform360/check_sample.py:/workspace/check_sample.py:ro" \
  "$image" python /workspace/check_sample.py > "$log_dir/deform360_check_sample_repro.log" 2>&1
tail -1 "$log_dir/deform360_check_sample_repro.log"

docker run --rm "$image" python -m pytest -q \
  /opt/deform360/tests/test_calibration.py \
  /opt/deform360/tests/test_timestamps.py \
  /opt/deform360/tests/test_undistort.py \
  /opt/deform360/tests/test_tactile.py \
  /opt/deform360/tests/test_dataset.py \
  > "$log_dir/deform360_core_tests_repro.log" 2>&1
tail -2 "$log_dir/deform360_core_tests_repro.log"

# Docker creates the robot NPZ with mode 0600; return sample artifacts to the
# workspace user so they remain inspectable outside the container.
docker run "${common[@]}" "$image" chown -R "$(id -u):$(id -g)" \
  /workspace/data/deform360

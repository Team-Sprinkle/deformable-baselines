#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data_root="${DEFORMABLE_DATA_ROOT:-/home/ubuntu/data/deformable-baselines}"
python_bin="${JOINT_TEST_PYTHON:-/home/ubuntu/venvs/deformable-data/bin/python}"
torch_site="${JOINT_TORCH_SITE:-/opt/pytorch/lib/python3.12/site-packages}"
train_steps="${INTEGRATION_TRAIN_STEPS:-3}"
run_unit="${RUN_UNIT_TESTS:-1}"
run_actual_data="${RUN_ACTUAL_DATA_TESTS:-1}"
run_actual_model="${RUN_ACTUAL_MODEL_TESTS:-1}"
run_training="${RUN_TRAINING_INTEGRATION:-1}"
timestamp="$(date +%Y%m%d_%H%M%S)"
output_dir="$root_dir/outputs/integration/$timestamp"
mkdir -p "$output_dir"

export DEFORMABLE_DATA_ROOT="$data_root"
export PYTHONPATH="$root_dir:$torch_site${PYTHONPATH:+:$PYTHONPATH}"

run_stage() {
    local name="$1"
    shift
    echo "=== $name ===" | tee "$output_dir/$name.log"
    "$@" 2>&1 | tee -a "$output_dir/$name.log"
    echo "PASS $name" | tee -a "$output_dir/summary.txt"
}

cd "$root_dir"

if [[ "$run_unit" == "1" ]]; then
    run_stage unit \
        "$python_bin" -m pytest -q \
        tests/test_*.py
fi

if [[ "$run_actual_data" == "1" ]]; then
    if [[ ! -d "$data_root" ]]; then
        echo "Missing actual data root: $data_root" >&2
        exit 1
    fi
    run_stage actual_data \
        "$python_bin" -m pytest -q -m actual_data \
        tests/integration/test_actual_unified_data.py
fi

if [[ "$run_actual_model" == "1" ]]; then
    run_stage actual_model \
        bash scripts/joint_training/run_actual_model_tests.sh
fi

if [[ "$run_training" == "1" ]]; then
    if [[ "$train_steps" -le 0 ]]; then
        echo "INTEGRATION_TRAIN_STEPS must be positive" >&2
        exit 1
    fi
    run_stage training \
        bash scripts/joint_training/run_hydra_train.sh \
        "trainer.config.max_steps=$train_steps" \
        "trainer.config.output_dir=/workspace/repo/outputs/integration/$timestamp/training"
fi

echo "Integration logs: $output_dir"
cat "$output_dir/summary.txt"

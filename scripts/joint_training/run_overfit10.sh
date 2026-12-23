#!/usr/bin/env bash
set -euo pipefail

steps="${OVERFIT_STEPS:-2000}"
target_loss="${OVERFIT_TARGET_LOSS:-0.01}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

exec bash "$(dirname "$0")/run_hydra_train.sh" \
    config_name=overfit10 \
    "trainer.config.max_steps=$steps" \
    "trainer.config.overfit_target_loss=$target_loss" \
    "$@"

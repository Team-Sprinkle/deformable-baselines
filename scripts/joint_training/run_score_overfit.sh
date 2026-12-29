#!/usr/bin/env bash
# Score trained checkpoints, see score_overfit.py. Paths are relative to the repository:
#   bash scripts/joint_training/run_score_overfit.sh --checkpoint outputs/overfit5_learned_material/last.pt
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export JOINT_TRAINING_ENTRY="scripts/joint_training/score_overfit.py"
exec bash "$(dirname "$0")/run_hydra_train.sh" "$@"

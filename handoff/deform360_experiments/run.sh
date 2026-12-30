#!/usr/bin/env bash
# Runs one script of this folder on the GPU server, inside the project's Docker image.
#   bash run.sh evaluate.py --set 21 --solver tlmpm --out tlmpm_21.json
# Needs node.env next to it (see README): NODE=user@host, KEY=path of the ssh key, REPO=repository on the server.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$here/node.env"
ssh_=(ssh -i "$KEY" -o BatchMode=yes -o ServerAliveInterval=30)
root="$(cd "$here/../.." && pwd)"
# The code of this checkout and these scripts go to the server first. Nothing there is deleted.
rsync -aR -e "${ssh_[*]}" --exclude __pycache__ "$root/./joint_training" "$root/./configs/joint_training" "$root/./tests" "$root/./scripts/joint_training" "$NODE:$REPO/"
rsync -a -e "${ssh_[*]}" --exclude __pycache__ --exclude node.env "$here/" "$NODE:$REPO/outputs/deform360_experiments_scripts/"
name="d360-$(basename "$1" .py)-$$"; args="$(printf '%q ' "$@")"
status=0
trap '"${ssh_[@]}" -n "$NODE" "docker stop -t 2 $name" >/dev/null 2>&1 || true' INT TERM
"${ssh_[@]}" -n "$NODE" "cd $REPO && mkdir -p outputs/deform360_experiments outputs/physgm_training/cache/warp && docker run --rm --name $name --gpus device=0 --network none \
  --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e WARP_CACHE_PATH=/workspace/cache/warp \
  -e PYTHONPATH=/workspace/repo:/workspace/repo/Deform360 -v \$PWD:/workspace/repo -v $DATA:$DATA -e DEFORMABLE_DATA_ROOT=$DATA \
  -v \$PWD/outputs/physgm_training/cache:/workspace/cache -w /workspace/repo/outputs/deform360_experiments_scripts \
  --entrypoint python3 deformable-physgm-empm:a10 $args" 2>&1 | { grep --line-buffered -v "^Module \|^Warp \|^   \|UserWarning\|t\.grad\|All-NaN slice\|far = .np" || true; } || status=$?
rsync -a -e "${ssh_[*]}" "$NODE:$REPO/outputs/deform360_experiments/" "$here/results/"
exit $status

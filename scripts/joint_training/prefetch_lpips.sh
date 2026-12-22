#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cache_dir="$root_dir/outputs/physgm_training/cache"
image_name="${PHYSGM_EMPM_IMAGE:-deformable-physgm-empm:a10}"

mkdir -p "$cache_dir"
docker run --rm \
    -v "$cache_dir:/workspace/cache" \
    --entrypoint python3 "$image_name" \
    -c 'from kiui.lpips import LPIPS; LPIPS(net="vgg"); print("LPIPS VGG ready")'

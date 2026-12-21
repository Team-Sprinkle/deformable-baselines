#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

apply_patch_once() {
  local repository=$1
  local patch_file=$2

  if git -C "$repository" apply --check "$patch_file"; then
    git -C "$repository" apply "$patch_file"
    echo "Applied: $patch_file"
    return
  fi

  if git -C "$repository" apply --reverse --check "$patch_file"; then
    echo "Already applied: $patch_file"
    return
  fi

  echo "Patch does not apply cleanly: $patch_file" >&2
  exit 1
}

apply_patch_once \
  "$root_dir/PhysTwin" \
  "$root_dir/patches/phystwin-synthetic-data.patch"
apply_patch_once \
  "$root_dir/empm" \
  "$root_dir/patches/empm-synthetic-data.patch"

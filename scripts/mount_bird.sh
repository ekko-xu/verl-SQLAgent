#!/usr/bin/env bash
# User-only, read-only view of byte-identical SQLite files on paired.
set -euo pipefail
cd "$(dirname "$0")/.."
mount_dir="$PWD/data/processed/train_databases"
image="$PWD/data/processed/train_databases.sqfs"
if [[ "$1" == "unmount" ]]; then
  if mountpoint -q "$mount_dir" && [[ $(findmnt -no FSTYPE -T "$mount_dir") == fuse.squashfuse ]]; then
    fusermount -u "$mount_dir"
  fi
elif [[ "$1" == "mount" ]]; then
  df -h /data
  test -f "$image"
  mkdir -p "$mount_dir"
  if ! mountpoint -q "$mount_dir"; then
    export LD_LIBRARY_PATH="$PWD/.runtime/sq/usr/lib/x86_64-linux-gnu:$PWD/.runtime/sq/lib/x86_64-linux-gnu"
    .runtime/sq/usr/bin/squashfuse -o ro "$image" "$mount_dir"
  fi
  findmnt -no TARGET,FSTYPE,OPTIONS -T "$mount_dir" | grep 'fuse.squashfuse ro,'
else
  echo "Usage: bash scripts/mount_bird.sh mount|unmount" >&2
  exit 2
fi

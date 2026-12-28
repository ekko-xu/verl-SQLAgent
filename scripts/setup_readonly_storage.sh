#!/usr/bin/env bash
# Extract signed Ubuntu archive packages to a project-private prefix, never run apt install.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
df -h /data
(( $(du -sxB1 .|cut -f1) + 5000000 < 30000000000 ))
mkdir -p .runtime/sq
for package in squashfuse libsquashfuse0 libfuse2; do
  df -h /data
  entry=$(apt-cache show "$package")
  archive=$(awk '/^Filename: / {print $2;exit}' <<<"$entry")
  sha=$(awk '/^SHA256: / {print $2;exit}' <<<"$entry")
  dst=.runtime/$package.deb
  curl -fsSL -m 60 --max-filesize 1500000 "https://archive.ubuntu.com/ubuntu/$archive" -o "$dst"
  echo "$sha  $dst" | sha256sum -c -
  echo "$sha  $archive"
  dpkg-deb -x "$dst" .runtime/sq
  rm "$dst"
done

#!/usr/bin/env bash
# Offline verification from merged-main + the source overlay. No data is opened.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "usage: $0 PYTHON RELEASE_DIR" >&2
  exit 2
fi
case "$1" in /*) py=$1;; *) py=$PWD/$1;; esac
# Do not resolve the interpreter symlink: that loses the virtualenv.
release=$(realpath "$2"); temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(cd "$release" && sha256sum -c SHA256SUMS.txt)
for name in "$release"/*-dev-model.zip; do
  unzip -tq "$name"
  unzip -q "$name" -d "$temp"
  bundle="$temp/$(basename "$name" .zip)"
  "$py" -m cpu_sentiment.cli chat --model "$bundle" --text 'A compelling and thoughtful film.'
  "$py" -m cpu_sentiment.cli chat --model "$bundle" --text 'A tedious and disappointing film.'
done

#!/usr/bin/env bash
# Run after packaging. The archive manifests cover compressed bytes; freeze covers model files.
set -euo pipefail
release=${1:?Usage: verify_kd_release.sh RELEASE_DIR}
root=$(cd "$release" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$root"; sha256sum -c SHA256SUMS.txt)
for file in "$root"/*.zip; do
  unzip -tq "$file"
  unzip -qo "$file" -d "$tmp"
done
source_root="$tmp/cpu-sentiment-lab-v0.4.0-source"
export PYTHONPATH="$source_root/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - "$tmp" <<'PY'
import json, sys
from pathlib import Path
from cpu_sentiment.data import sha256
root = Path(sys.argv[1])
for arm in ('kd','ce'):
    home = root/f'cpu-sentiment-{arm}-v0.4.0'
    freeze = json.loads((home/'freeze.json').read_text())
    for fname, h in freeze[arm]['bundle_sha256'].items():
        assert sha256(home/fname) == h, (arm, fname)
    assert json.loads((home/'model.json').read_text())['distillation']['seed'] == freeze[arm]['selected']['seed']
PY
for arm in kd ce; do
  model="$tmp/cpu-sentiment-$arm-v0.4.0"
  for text in 'The performances were wonderful.' 'The movie was a dull waste of time.'; do
    python -m cpu_sentiment.cli --threads 1 chat --model "$model" --text "$text"
  done
done
(cd "$tmp"; ! find . \( -name '.git' -o -name 'train-*.parquet' -o -name 'stsa.*' -o -name 'teacher-train' \) -print | grep .)

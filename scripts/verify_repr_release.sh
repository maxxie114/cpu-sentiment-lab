#!/usr/bin/env bash
set -euo pipefail
release=$(cd "${1:?Usage: verify_repr_release.sh RELEASE_DIR}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$release"; sha256sum -c SHA256SUMS.txt)
for z in "$release"/*.zip; do unzip -tq "$z"; unzip -qo "$z" -d "$tmp"; done
export PYTHONPATH="$tmp/cpu-sentiment-lab-v0.5.0-source/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - "$tmp" <<'PY'
import json,sys
from pathlib import Path
from cpu_sentiment.data import sha256
root=Path(sys.argv[1])
for model in root.glob('cpu-sentiment-repr-*'):
    arm=model.name.removeprefix('cpu-sentiment-repr-').removesuffix('-v0.5.0')
    freeze=json.loads((model/'freeze.json').read_text())
    for name,h in freeze['primary'][arm]['bundle_sha256'].items():
        assert sha256(model/name)==h,(arm,name)
    assert {p.suffix for p in model.iterdir()}<={'.safetensors','.txt','.json','.md'}
    assert len(list(model.glob('*.safetensors')))==1
assert not list(root.rglob('*.parquet')) and not list(root.rglob('*.npy')) and not list(root.rglob('.git'))
PY
for d in "$tmp"/cpu-sentiment-repr-*; do
  for text in 'The film was a genuine pleasure to watch.' 'A tedious film with dreadful acting.'; do
    python -m cpu_sentiment.cli --threads 1 chat --model "$d" --text "$text"
  done
done

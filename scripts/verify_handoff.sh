#!/usr/bin/env bash
# Run from the parent of the source repository, with the CPU venv active.
set -euo pipefail
set -x
D=${1:?deliverable directory}
V=${2:?fresh verification directory}
(cd "$D" && sha256sum -c SHA256SUMS.txt)
mkdir "$V"
python - "$D" "$V" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import sys
src, dst = map(Path, sys.argv[1:])
for p in sorted(src.glob('*.zip')):
    with ZipFile(p) as z:
        for name in z.namelist():
            q = Path(name)
            assert not q.is_absolute() and '..' not in q.parts
            assert set(q.parts).isdisjoint({'.git', '.venv', 'sst', 'lab-work', '__pycache__'})
            assert not name.endswith(('.pt', '.jsonl', '.parquet'))
        z.extractall(dst)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for bundle in "$V"/cpu-sentiment-*; do
  [ -f "$bundle/model.safetensors" ] || continue
  PYTHONPATH="$V/cpu-sentiment-lab/src" python -m cpu_sentiment.cli --threads 2 chat \
    --model "$bundle" --text 'The cast made every quiet scene count.'
done
(cd "$V/cpu-sentiment-lab" && PYTHONPATH=src python -m pytest -q)
python -m pip wheel --no-deps --no-build-isolation "$V/cpu-sentiment-lab" -w "$V/wheels"

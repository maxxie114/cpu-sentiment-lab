#!/usr/bin/env bash
set -euo pipefail
release=$(cd "${1:?release directory}" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
(cd "$release"; sha256sum -c SHA256SUMS.txt)
for archive in "$release"/*.zip; do unzip -tq "$archive"; unzip -qo "$archive" -d "$tmp"; done
export PYTHONPATH="$tmp/sentiment-research-v0.6.0-source/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - "$tmp" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); verify=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert not list(p.rglob('*.parquet')) and not list(p.rglob('*local-test-scores*')) and not list(p.rglob('*.pt')) and not list(p.rglob('.git'))
for kind in ('classical','neural','blend'):
    d=p/f'sentiment-research-{kind}-v0.6.0'
    if not d.exists():continue
    f=json.loads((d/'freeze.json').read_text())
    for model,folder in ([(kind,d)] if kind!='blend' else [('blend-word',d/'word'),('blend-char',d/'char')]):
        for n,h in f['models'][model]['sha256'].items():assert verify(folder/n)==h,(kind,n)
d=p/'sentiment-research-sst-dev-only-v0.6.0'
f=json.loads((d/'SST-DEV-ONLY.json').read_text())
best=min(f['runs'],key=lambda m:(-m['dev']['accuracy'],m['dev']['loss'],m['arm']))
for n,h in best['bundle_sha256'].items():assert verify(d/n)==h,n
PY
for model in "$tmp"/sentiment-research-{classical,neural,blend}-v0.6.0; do
  [[ -d "$model" ]] || continue
  python -m cpu_sentiment.research_predict --model "$model" --text 'What a charming and wonderful movie with superb performances.'
  python -m cpu_sentiment.research_predict --model "$model" --text 'An awful waste of time, boring and painfully bad.'
done
python -m cpu_sentiment.cli --threads 1 chat --model "$tmp/sentiment-research-sst-dev-only-v0.6.0" --text 'A smart and genuinely lovely film.'
python -m cpu_sentiment.cli --threads 1 chat --model "$tmp/sentiment-research-sst-dev-only-v0.6.0" --text 'Dreary and utterly unwatchable.'

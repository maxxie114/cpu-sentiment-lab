#!/usr/bin/env bash
# Run from the repository root with the tested environment active.
set -euo pipefail
set -x
phase=${1:?use benchmark, pilot-scratch, pilot-pretrained, replicate, freeze, or evaluate}
W=${2:-lab-work}
D="$W/sst"
R="$W/runs"
B="$W/bert"
fit() {
  local kind=$1 id=$2 seed=$3 lr=$4 drop=$5 epochs=$6
  local init=()
  if [ "$kind" = pretrained ]; then init=(--bert "$B"); fi
  sentiment --threads 2 train --data "$D" --out "$R/$id" --kind "$kind" \
    "${init[@]}" --seed "$seed" --lr "$lr" --dropout "$drop" --epochs "$epochs" \
    --batch 64 --max-len 48 --patience 3
}
case "$phase" in
  benchmark)
    for kind in scratch pretrained; do
      if [ "$kind" = scratch ]; then lr=.002; init=(); else lr=.0005; init=(--bert "$B"); fi
      for threads in 1 2; do
        sentiment --threads "$threads" train --kind "$kind" "${init[@]}" --data "$D" \
          --out "$R/bench-$kind-$threads" --lr "$lr" --max-len 48 --batch 64 --epochs 1 --benchmark-steps 24
      done
    done ;;
  pilot-scratch)
    sentiment --threads 2 baseline --data "$D" --out "$R/baseline.json"
    fit scratch scratch-a-s17 17 .002 .15 10
    fit scratch scratch-b-s17 17 .001 .25 10 ;;
  pilot-pretrained)
    fit pretrained pretrained-a-s17 17 .0005 .10 8
    fit pretrained pretrained-b-s17 17 .0002 .20 8 ;;
  replicate)
    for kind in scratch pretrained; do
      read -r name lr drop epochs < <(python - "$R" "$kind" <<'PY'
import json, sys
from pathlib import Path
runs, kind = Path(sys.argv[1]), sys.argv[2]
records = [json.loads((runs / f'{kind}-{label}-s17' / 'run.json').read_text()) for label in ('a', 'b')]
assert all(r['status'] in {'early_stop','complete'} for r in records)
best = min(records, key=lambda r: (-r['best']['validation']['accuracy'], -r['best']['validation']['macro_f1'], r['id']))
c = best['config']
print(best['id'].rsplit('-', 1)[0], c['lr'], c['dropout'], c['epochs'])
PY
      )
      for seed in 29 43; do fit "$kind" "$name-s$seed" "$seed" "$lr" "$drop" "$epochs"; done
    done ;;
  freeze)
    sentiment --threads 2 freeze --runs "$R" --out "$W/frozen.json" ;;
  evaluate)
    sentiment --threads 2 evaluate --data "$D" --runs "$R" --freeze "$W/frozen.json" --out "$W/final" ;;
  *) echo "unknown phase: $phase" >&2; exit 2 ;;
esac

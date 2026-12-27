#!/usr/bin/env bash
# Run from the repository root. Existing completed stages are never rerun.
# Usage: scripts/run_local_order_dev.sh PYTHON SST_TRAINVAL TREE_A TREE_B BASE_BUNDLE PRIOR_RUN UNLABELED OUT_ROOT
set -euo pipefail
if [ "$#" -ne 8 ]; then
  echo "usage: $0 PYTHON SST_TRAINVAL TREE_A TREE_B BASE_BUNDLE PRIOR_RUN UNLABELED OUT_ROOT" >&2
  exit 2
fi
py=$1; data=$2; tree_a=$3; tree_b=$4; base=$5; prior=$6; unsup=$7; output=$8
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$output"
order="$output/sst-local-order"; probe="$output/sst-synthetic-scope-probe"; hard="$output/sst-hardteach"; weight="$output/sst-weight-path"
if [ ! -f "$probe/lock.json" ]; then
  "$py" -m cpu_sentiment.research_scope_probe lock --order-out "$order" --out "$probe"
fi
args=(--data "$data" --tree-a "$tree_a" --tree-b "$tree_b" --base "$base" --out "$order")
if [ ! -f "$order/freeze.json" ]; then
  "$py" -m cpu_sentiment.research_local_order fit "${args[@]}" 2>&1 | tee -a "$output/sst-local-order-console.log"
  "$py" -m cpu_sentiment.research_local_order freeze "${args[@]}" 2>&1 | tee -a "$output/sst-local-order-console.log"
fi
if [ ! -f "$probe/report.json" ]; then
  "$py" -m cpu_sentiment.research_scope_probe score --order-out "$order" --base "$base" --out "$probe" 2>&1 | tee -a "$output/sst-synthetic-scope-probe-console.log"
fi
if [ ! -f "$order/report.json" ]; then
  "$py" -m cpu_sentiment.research_local_order dev "${args[@]}" 2>&1 | tee -a "$output/sst-local-order-console.log"
fi
args=(--data "$data" --base "$base" --prior-run "$prior" --unlabeled "$unsup" --out "$hard")
if [ ! -f "$hard/freeze.json" ]; then
  "$py" -m cpu_sentiment.research_hardteach fit "${args[@]}" 2>&1 | tee -a "$output/sst-hardteach-console.log"
  "$py" -m cpu_sentiment.research_hardteach freeze "${args[@]}" 2>&1 | tee -a "$output/sst-hardteach-console.log"
fi
if [ ! -f "$hard/report.json" ]; then
  "$py" -m cpu_sentiment.research_hardteach dev "${args[@]}" 2>&1 | tee -a "$output/sst-hardteach-console.log"
fi
if [ ! -f "$weight/report.json" ]; then
  "$py" -m cpu_sentiment.research_weight_path --data "$data" --prior-run "$prior" --confidence-run "$output/sst-confidence" --out "$weight" 2>&1 | tee -a "$output/sst-weight-path-console.log"
fi
"$py" -m pytest -q 2>&1 | tee "$order/offline-tests.log"

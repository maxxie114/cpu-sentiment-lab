#!/usr/bin/env bash
# Usage: run_sst_cad_dev.sh PYTHON SST_TRAIN_DEV BASE CAD_PAIR_TSV CAD_LICENSE IMDB_TRAIN LOCAL_TEACHER OUT
set -euo pipefail
if [ "$#" -ne 8 ]; then
  echo "usage: $0 PYTHON SST_TRAIN_DEV BASE CAD_PAIR_TSV CAD_LICENSE IMDB_TRAIN LOCAL_TEACHER OUT" >&2
  exit 2
fi
py=$1; data=$2; base=$3; cad=$4; license=$5; train=$6; teacher=$7; out=$8
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$out"
args=(--data "$data" --base "$base" --cad "$cad" --license "$license" --imdb-train "$train" --teacher "$teacher" --out "$out")
if [ ! -f "$out/freeze.json" ] && [ ! -f "$out/insufficient.json" ]; then
  "$py" -m cpu_sentiment.research_cad fit "${args[@]}" 2>&1 | tee -a "$out/console.log"
  if [ ! -f "$out/insufficient.json" ]; then
    "$py" -m cpu_sentiment.research_cad freeze "${args[@]}" 2>&1 | tee -a "$out/console.log"
  fi
fi
if [ ! -f "$out/report.json" ] && [ ! -f "$out/insufficient.json" ]; then
  "$py" -m cpu_sentiment.research_cad dev "${args[@]}" 2>&1 | tee -a "$out/console.log"
fi

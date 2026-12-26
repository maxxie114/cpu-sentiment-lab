#!/usr/bin/env bash
# No held-out command or download is run here.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'Usage: run_research_dev.sh output-dir imdb-train-parquet imdb-unsupervised-parquet sst-data prior-v0.5-run' >&2
  exit 2
fi
r=$1 train=$2 unsup=$3 sst=$4 prior=$5
mkdir -p "$r"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cpu_sentiment.research_imdb --train-file "$train" --out "$r/lexical" | tee -a "$r/lexical-console.log"
python -m cpu_sentiment.research_ordinal --prior-run "$prior" --data "$sst" --out "$r/sst-ordinal" | tee -a "$r/sst-ordinal-console.log"
python -m cpu_sentiment.research_pseudo --train-file "$train" --unlabeled "$unsup" --lexical "$r/lexical" --out "$r/pseudo" | tee -a "$r/pseudo-console.log"
python -m cpu_sentiment.research_hybrid --train-file "$train" --out "$r/neural" | tee -a "$r/neural-console.log"
python -m cpu_sentiment.research_neural_oof --train-file "$train" --lexical "$r/lexical" --neural "$r/neural" --out "$r/oof" | tee -a "$r/oof-console.log"
python -m cpu_sentiment.research_surface --prior-run "$prior" --data "$sst" --out "$r/sst-surface" | tee -a "$r/sst-surface-console.log"

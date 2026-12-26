# Matched teacher-confidence sampling: SST development only

Both arms continue the same previously randomly initialized feature student, using the same existing local DistilBERT supervision. No teacher weights or new labels were used here. The 22,000-snippet IMDb training-only cache was re-bound to the original SST exclusion set and verified by hash. This is a new protocol, separate from the already sealed v0.5/v0.6 test results.

Each arm used **13,197** cached train snippets, exactly matched by teacher-predicted polarity and WordPiece length bin. 7,932 snippets occurred in both arms. The only selection change was stable hash-random choice versus descending absolute teacher margin within strata. Both arms use two transfer epochs and two supervised SST root epochs with equal schedules, seeds, data size and losses. Confidence margins are heuristic, not calibrated correctness.

| Arm | Original SST dev | Loss | Last internal | Checkpointed wall seconds |
|---|---:|---:|---:|---:|
| Starting random-origin feature model | 80.16% | 0.7278 | — | — |
| stratified-random | 81.08% (707/872) | 0.7253 | 92.48% | 166.8 |
| stratified-high-margin | 82.22% (717/872) | 0.6842 | 92.71% | 165.7 |

High confidence minus random: **+1.15 pp** (+10 sentences). The previously recommended v0.5.0 deployment model scored **81.65% dev and 82.76%** on the previously used original SST test. No new SST test, IMDb test or Yelp test was opened by this study. Do not infer a new test improvement from this repeated dev comparison.

To reproduce in a clean checkout of the v0.6.0 research source plus this supplement, place the included `research_confidence.py` under `src/cpu_sentiment/`, its JSON under `configs/`, and use the original v0.5.0 verified cached-feature run. Set `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, then run:

```sh
python -m cpu_sentiment.research_confidence --sst-data ./sst-train-dev --imdb-unsupervised ./imdb-unsupervised --prior-run ./prior-v0.5-run --out ./confidence-run --config configs/research-sst-confidence-v1.json
```

No dataset, teacher weights, optimizer state, or row-level targets are distributed. The experimental checkpoints are **SST dev-only**.

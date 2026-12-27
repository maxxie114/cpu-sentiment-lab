# Fresh-seed SST: dev evaluator and independent arithmetic audit

**Reviewable code, not a results release.** The frozen training protocol already fixed the primary and secondary comparisons. These companion scripts were written after training started, before all nine endpoints were frozen and before any new development inference. The offline tests use synthetic examples and temporary directories. No original review text, labels, model states, private IDs, or predictions are in this package.

## Integration

Add `analysis-v1/` beside the existing `study/` from the [verified pre-fit package](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), not inside `src/cpu_sentiment`. Put these notes in a new evaluation-specific document; do not replace an existing README. Paths in this archive are relative to the extracted bundle, not necessarily to the repository root. There is no reason to wait for the model or publish weights. The training base stays at [PR27 commit 8300039](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7); a later source checkout is not a replacement for the exact execution base.

| Item | SHA-256 |
|---|---|
| Pre-fit ZIP | `d749bf33f32dbbeb61be87774f811953ef8a0c7f5ab28b0607df10ee4c8d8b75` |
| Pre-fit protocol | `7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920` |
| Private training target manifest | `c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a` |
| Ordered 872-row reused-dev identity | `afdac0539efed194fef3b65cd6e9f62e1b1f2227f92f63bbe4f6ee839bc89b7f` |

## What is checked

1. `evaluate_frozen.py` requires a separately supplied freeze digest, matching source archive, protocol, configuration, input and target bindings, runtime, all nine endpoint records, all 225 checkpoint payload hashes and matched per-seed history digests. It restores the terminal optimizer state of each arm and checks the endpoint tensors, recorded prefixes and RNG. It does not deserialize every intermediate optimizer state. Only after all nine pass can the evaluator load the repeatedly reused SST development rows for inference. The historical split builder used dev text for exclusion before fitting; this is not blind validation.
2. For a fresh, dedicated output directory, it writes a marker before any model forward pass, rejects existing output, and records strict binary integer predictions and finite float32 logits privately. It rechecks the implied class and log loss. Do not use a different output path to bypass an earlier attempt: a single operator must preserve and reconcile interrupted evidence. The directory guard is not a platform-wide registry.
3. `paired_analysis.py` in the pre-fit package computes **edit − replay** (primary) and **anneal − edit** (secondary) across the same three seeds. Use the final step 5,082 only, 20,000 shared normalized-sentence bootstrap draws, RNG seed 20261227, and seed-to-seed dispersion separately. The interval describes fixed runs on a reused split, not the probability of success on new reviews.
4. `audit_predictions.py` independently recomputes classification, stable log loss, corrected/newly-wrong counts, seed means and dispersion, and the 20,000 draws from saved logits without running a model. Its row-based vectorized resampling is valid here only because all 872 keys are unique; the code rejects any other grouping. Independent arithmetic is not an independent data source.

## Tests

The recorded [offline test output](checks/evaluation-verified.log) covers 19 cases, including a failed ninth endpoint before any input load or prediction, noninteger predictions, malformed logits, a final short batch, hash guards, and interval recomputation. A mock initially omitted timing and training-summary fields; those fixture fields were supplied without changing the evaluator or estimands. These tests do not replace actual post-freeze checks.

From the extracted archive, with `PR27` and `PREFIT` set to absolute paths for an unmodified base checkout and extracted pre-fit ZIP:

```sh
sha256sum -c SHA256SUMS
export PYTHONPATH="$PR27/src:$PREFIT/study"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -m pytest -q -p no:cacheprovider analysis-v1
```

Run only these synthetic tests in public CI. Actual inference requires the approved private assets, the exact training environment and the completed freeze. No test-set access or independent accuracy claim is part of this package.

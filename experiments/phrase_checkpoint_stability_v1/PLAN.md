# Separate checkpoint-stability check after the phrase-model near miss

Prespecified before averaging or evaluation. The preceding fixed run scored 22,990/25,000 IMDb and 1,455/1,821 SST: it missed the strict IMDb teacher threshold by three reviews. That result stays a failure; no alternate old checkpoint will be test-scored.

This follow-up tests simple weight averaging, inspired by https://proceedings.mlr.press/r16/izmailov18a.html. It is not a reproduction of SGD/cyclical-LR SWA: the available checkpoints were trained with AdamW and decay. All averages are single standalone Transformers with the same architecture; no inference ensemble, classical predictor, teacher parameters, routing, or new pretrained weights.

Exactly three averages, with equal weight per input checkpoint:
1. `strong_late`: refine-1.0 steps 1000 and 1500.
2. `strong_all`: refine-1.0 steps 500, 1000, 1500.
3. `all_refinement`: both refine-0.25 and refine-1.0 at steps 500, 1000, 1500.

Verify source checkpoint hashes. Accumulate floating weights in float64, cast once to float32; no batch-normalization statistics exist to recalibrate. Do not fit any coefficients, biases, thresholds, optimizer steps or labels. The training-only auxiliary heads are excluded.

Read only the original development sets. The stricter release-to-test gate is >=2,873/3,078 IMDb correct and >=702/872 SST correct: at least 10 and 9 more correct examples than the teacher. Select passing candidates by the smaller per-domain accuracy gain, then mean accuracy, then lower mean log loss, then name. If none passes, stop with NO official test access. If one passes, freeze its hash before any separate final scoring; score only that nominee and keep the unchanged strict official success criteria (>22,993 IMDb AND >1,439 SST).

This is an adaptive follow-up after known aggregate test results, so any eventual test result remains exploratory and reused-benchmark evidence. No individual test errors are used in construction or selection. Existing releases remain unchanged. GPU validation only; no paid services or new training.

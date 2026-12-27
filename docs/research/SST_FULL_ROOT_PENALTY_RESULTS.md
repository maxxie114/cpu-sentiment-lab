# L2-SP reduces drift, but the full-root study stays below 84% on reused SST dev

**Decision: retain the existing recommendation.** A penalty pulling the binary Transformer towards its initial seed201 weights improved all four comparisons with their matched zero-penalty controls. The mean gain was **0.315 percentage points** (83.400% → 83.716%), or 2.75 more correct classifications per 872-row run. Only ten distinct sentences changed correctness in any pair. No endpoint exceeded **731/872 (83.83%)**. This study did not close the gap to 90%. It is not an independent test or a reason to change the preselected seed201 evaluation candidate or the v0.5 deployment recommendation.

## What changed

The primary quantity was the mean of the four paired differences in binary accuracy. Each row compares two **new 126-update** continuations, not a historical 24-update control. “Fixed” and “lost” count correct classifications gained and lost by L2-SP relative to its own control. All columns use the same repeatedly reused original SST development split.

| Phrase source / continuation seed | Sham | L2-SP | Difference (pp) | Fixed / lost | Final distance from seed201, sham → L2-SP |
|---|---:|---:|---:|---:|---:|
| Old / 461 | 723 (82.91%) | 727 (83.37%) | +0.459 | 4 / 0 | 1.842 → 1.035 |
| Broad / 461 | 730 (83.72%) | 731 (83.83%) | +0.115 | 1 / 0 | 1.627 → 0.931 |
| Old / 467 | 729 (83.60%) | 731 (83.83%) | +0.229 | 3 / 1 | 1.835 → 1.034 |
| Broad / 467 | 727 (83.37%) | 731 (83.83%) | +0.459 | 4 / 0 | 1.679 → 0.965 |

The net change is `(12 − 1) / (4 × 872)`. These are **not 3,488 independent observations**. The [anonymous change histogram](../../reports/full-root-penalty/change-patterns.json) records one character per table row, in order: `+` fixed, `-` newly wrong, `0` unchanged. Of 872 sentences, 862 never changed correctness, seven improved in just one pair, one improved in two, one improved in three and one became wrong in one pair. The histogram is a post-run diagnostic, not a new endpoint.

The predeclared descriptive 95% percentile interval was **[+0.086, +0.602] pp**. All 872 normalized sentence keys were distinct. A single draw of keys was shared across the four paired differences in each of 10,000 replicates (NumPy default RNG, seed 20270103). This conditions on these fixed runs. It does not cover seed-to-seed uncertainty, prior selection using this split, or generalization to unseen reviews. The two continuation seeds and two related phrase sources share one starting model. A positive interval here is not independent confirmation.

Mean final parameter distance fell from 1.746 to 0.991. Mean cross-entropy went **up** slightly, 0.56595 → 0.56629; the accuracy gain was not accompanied by better mean log loss. Earlier [shorter continuations](SST_SYMMETRIC_SCREEN_RESULTS.md) reached 735/872. That historical figure is useful context, not a matched estimate of the effect of training longer.

## Intervention and limitations

- The model is a three-block, width-256, 9,610,754-parameter student with originally random weights. It inherits pretrained SST-2 DistilBERT supervision and WordPiece vocabulary. These were **not** eight fresh initializations. There is no inference ensemble.
- Each arm used one shuffled pass over the **6,047 eligible** training roots, not all SST trees, and 4,032 draws from its 756-phrase cohort. Same-source pairs shared the plan, initial model, optimizer configuration, pre-forward RNG trace and final RNG state. Across sources the texts and difficulty differ. Exact-key screens cannot exclude ancestry or upstream teacher exposure. See [cohort history](SST_SYMMETRIC_SCREEN_RESULTS.md), [metadata correction](SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md) and [timing qualification](SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md).
- The precise loss in [the frozen code](../../src/cpu_sentiment/full_root_penalty.py) is `0.70 × smoothed root CE + 0.30 × seed201 root KL + 0.40 × gold phrase KL + b × 0.005 × ||θ − θ201||²`. Both arms compute the penalty and a zero-weight phrase teacher KL. Only `b` changes, from 0 to 1. Global clipping can change the effective task gradient. Both arms use fused AdamW, LR 0.000065 and decay 0.02. The [L2-SP paper](https://proceedings.mlr.press/v80/li18a.html) motivates the penalty, not a promised effect for SST.
- The [plan inspection](../../reports/full-root-penalty/postrun-plan-audit.log) found concatenated shuffled permutations, **not** 16 positive and 16 negative slots per batch. Positive counts ranged from 9–25 (461) and 10–23 (467); one batch for seed 461 duplicated a slot. Each phrase still appeared five or six times. With a batch mean, the last 47 roots each have 48/47 the coefficient of a root in a full batch. Both conditions share these details.
- The inherited split builder reads reused dev rows before fit for exclusion. No new dev predictions were made until all eight endpoints were frozen. **No original SST, IMDb or Yelp test input or answer was opened** for this study. A reused-dev result cannot clear the independent evidence gate for new weights. No weights, raw data or per-row predictions accompany this report.

## Evidence and audit

The [operative design](SST_FULL_ROOT_PENALTY_DESIGN.md), earlier [design text](SST_FULL_ROOT_L2SP_DESIGN.md), [train-state diagnostic](SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md) and [actual runtime](SST_L2SP_RUNTIME.md) are preserved byte-for-byte. The protocol was recorded before this fit, after earlier dev results, not as a blinded preregistration or independently trusted timestamp. The [public protocol archive](https://pub.hyperagent.com/api/published/pbf01MATWM1QP_05JB6F4TKP0D1W3G/protocol.zip) contains the original analysis source, not this later audit. Base: `8300039993b851443c2954937e7c1fd6b98653f7`.

| Evidence | SHA-256 |
|---|---|
| Protocol ZIP | `79a65405883ae47eb4770e51dd37f426ce9c86229375960266fa894d808702fd` |
| [Protocol JSON](../../reports/full-root-penalty/protocol.json) | `2ac572bbdc72289c7754b4cbfeeef921f5f74d5f33179ff1b4ac48d545ad7149` |
| [Freeze](../../reports/full-root-penalty/freeze.json) | `cf19e88b8bddef919e9cbb70838b33e93ea5e7a064074f1a906d35d61b7a303b` |
| [Aggregate results](../../reports/full-root-penalty/report.json) | `6850f66248e53ead27c069faef0510b8f5cf836fe0cfc9efb1f6a54af65373bc` |

The restored environment matched the recorded runtime, all 145 source entries and 44 input hashes. The original `dev` stage checked all eight frozen bundles and histories at steps 42/84/126 before scoring. There was no prior dev cache. The inherited membership check alone would accept booleans or binary-valued floats. A separate post-run audit required `type(value) is int` and binary membership for **all 6,976 predictions**, checked their model and ordered-row bindings, recomputed correctness, gains/losses, and reproduced the interval using integer differences. The scoring source was not altered. Cross-entropy is the recorded inference value, not independently recomputed from hard predictions.

Run from the repository root:

```sh
python scripts/audit_full_root.py
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

The first command needs only Python's standard library. It verifies public hashes, arm identities, plan/RNG pairing, checkpoint **records**, counts and effect arithmetic, not private tensor contents or inference. The optional `--private-run DIR --sst-dir DIR` mode additionally requires `PYTHONPATH=src`, the local prediction cache and pinned dev files to reproduce the row checks and bootstrap. The locked training program uses fixed paths and private inputs; it is not a portable, one-command replication. `starting_point_regularization.py` supplies inherited helpers; its separate earlier entry point was **not** this study's runner. The post-run audit script and its tests were not in the original protocol.

[Fit log](../../reports/full-root-penalty/fullroot-fit-console.log): 1,008 total updates; summed recorded arm time 735.83 s wall and 732.39 s process CPU. Peak cumulative process RSS was 1,772.45 MiB. These exclude shared setup, evaluation and any uncheckpointed lost work, and are not a billing measurement.

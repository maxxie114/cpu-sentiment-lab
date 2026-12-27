# Six versus three blocks on binary SST

**More depth did not improve this training recipe.** At the same training exposure, six blocks averaged **78.17%** versus **79.47%** for the three-block replay controls on the repeatedly reused 872-sentence SST development set. The locked difference was **−1.300 percentage points**, with a descriptive paired 95% interval of **[−2.676, +0.038] pp**. Six blocks took **1.79×** as much recorded training-segment wall time. Only one of three seeds gained accuracy. These results do not support promoting the larger student or simply making it deeper again.

This is a completed, adaptive development comparison, **not independent validation**. It does not establish that deeper models are intrinsically worse. All three treatments finished, were frozen together and were evaluated once. Previously recorded control predictions were reused unchanged. No original SST, IMDb or Yelp test file was opened. No model or checkpoint is released. Seed201 remains the independent-evaluation nominee and v0.5 the deployment recommendation. The 90% independent-evidence requirement is not met.

## Results at the six fixed endpoints

Each accuracy uses the same 872 dev sentences. Changes are six minus three, computed before rounding. “Fixed / lost” are paired correctness changes, not changes in confidence. Lower log loss is better. [Locked report](evidence/depth/report.json) · [Arithmetic audit](evidence/depth/audit.json)

| Seed | Three blocks | Six blocks | Change, pp | Fixed / lost | Log loss, three → six |
|---|---:|---:|---:|---:|---:|
| 503 | 695 · 79.70% | 673 · 77.18% | −2.523 | 47 / 69 | 0.6816 → 0.6419 |
| 509 | 694 · 79.59% | 697 · 79.93% | +0.344 | 49 / 46 | 0.6844 → 0.6903 |
| 521 | 690 · 79.13% | 675 · 77.41% | −1.720 | 43 / 58 | 0.7072 → 0.7225 |
| **Mean** | **79.47%** | **78.17%** | **−1.300** | **139 / 173 total** | **0.6911 → 0.6849** |

Across the three pairs, the net changes were −22, +3 and −15, or **34 fewer correct seed–sentence decisions**. They are not 2,616 independent sentences. At least one seed changed correctness on 230 distinct sentences. Two sentences improved for all three seeds; no sentence worsened for all three. The aggregate deficit came from many changes, not one common set of failures. Log loss decreased by 0.00620 on average, driven by seed 503. The other two seeds had higher log loss. This does not establish a general calibration benefit.

**Uncertainty.** The sample SD of the three paired accuracy effects is 1.479 pp. Each of 20,000 prespecified draws resampled normalized-sentence groups with replacement and used the same draw for all seed pairs (NumPy default RNG 20261229). All 872 groups were distinct. The reported percentile interval includes zero; a small positive effect cannot be excluded on this analysis. It conditions on these models and does not account for seed sampling, adaptive reuse, possible film/review clustering or prior teacher exposure. It is not a confirmatory population interval.

## What was controlled

- [PR36 pre-fit source and protocol](https://pub.hyperagent.com/api/published/pbf01MAVCQ144_WKQ5SB3AXY4FPCSP/sst-depth-six-prefit-v1.zip) · [original replay study](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) · [PR27 inference implementation](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/src/cpu_sentiment/repr_model.py#L12-L42)
- Both student lineages began from random weights and used the pretrained WordPiece vocabulary and supervision from pretrained SST-2 DistilBERT. No teacher weights or trained three-block tensors were loaded into the new starts. The teacher is not an inference component. Width 256, input limit 64, data, batch plans, objectives and learning-rate schedules stayed fixed.
- Common blocks were placed at six-block positions 1, 3 and 6. Blocks 2, 4 and 5 were independently initialized, with separate dropout random streams. Teacher features at layers 3 and 6 were matched to student layers 2 and 3 of three, or 3 and 6 of six. All 25 stochastic trace prefixes per seed and terminal RNG states matched their paired replay controls. This pairs sampling and shared random draws, not hidden activations or gradients.
- Contextual parameters doubled from 1,581,312 to 3,162,624, while total deployed parameters rose from 9,610,754 to 11,192,066. Each student had 4,830 expansion updates over seven passes of 66,215 labeled inputs, with extra clean teacher-only replay, then 252 updates over four gold-only passes on 6,047 roots. No seed substitution, intermediate scoring, best-checkpoint selection or architecture-specific retuning. These are **equal-update, not equal-compute** results; extra depth also changes optimization.

## Secondary diagnosis: absent training contexts are not the whole gap

This analysis was designed during the last fit and run **after** the locked audit, from cached decisions only. It is supplementary, not a second primary metric. It never changed the fit or model choice. [Counts and length strata](evidence/exposure.json) · [Earlier context audit](https://pub.hyperagent.com/api/published/pbf01MAV720KX_9JGD3GWKJ092HQGB/sst-transfer-gap-audit-v1.zip)

A WordPiece is called missing here if it never appeared in a clean training sequence from the 66,215-row roster. This is not a literal unknown token: projected lexical supervision can still sample that ID. Among 872 dev sentences, 312 contained at least one of the 440 missing-context IDs (471 occurrences). Special boundary tokens and padding do not count.

| Context group | Sentences | Three-block accuracy | Six-block accuracy | Missed by all six endpoints |
|---|---:|---:|---:|---:|
| Every piece appeared in a training context | 560 | 81.25% | 80.48% | 42 |
| At least one missing-context piece | 312 | 76.28% | 74.04% | 34 |

The missing-context rows were longer: 123/312 versus 92/560 were 33–64 tokens. Reweighting both groups to the same pooled length distribution (≤16, 17–32 and 33–64 tokens including boundaries) narrowed the missing-minus-covered gap from **−4.97 to −1.89 pp** at three blocks and from **−6.44 to −3.46 pp** at six. The association even reverses within the middle length band. These coarse strata do not control domain, label, topic or difficulty; they do not identify a causal effect.

**Why this matters for the target:** the three-block controls got 1,365 of 1,680 covered seed–sentence decisions right. Even hypothetically fixing every decision in the other group while keeping the covered decisions unchanged would yield only (1,365 + 936) / 2,616 = **87.96%** on this reused split. For six blocks the analogous arithmetic is **87.46%**. These are not achieved scores, a limit on vocabulary learning generally, or an independent release argument. They rule out an intervention confined to those 312 sentences as a sufficient route to a 90% mean here. A useful next test should also change how the model learns contextual distinctions among already-covered words.

## Recovery and compute

| Seed | Three-block segment wall, s | Six-block segment wall, s | Six-block ledger, s | Six-block process peak, MiB |
|---|---:|---:|---:|---:|
| 503 | 1,109.68 | 2,020.12 | 2,394.59 | 2,250.10 |
| 509 | 1,026.69 | 1,943.92 | 1,946.64 | 2,060.14 |
| 521 | 1,136.87 | 1,896.36 | 1,899.20 | 2,095.91 |
| Total | 3,273.24 | 5,860.40 | 6,240.43 | — |

There were **15,246 new updates and 75 durable checkpoints**. Recorded successful segment CPU time was 11,588.63 vs 6,464.47 seconds for the three replay controls combined. Segment wall time excludes work lost to interruptions. The separate ledger includes restore/setup, writes and export, plus full reservations on interruption. The per-seed cap was 2,400 seconds. Shared prerequisite verification, testing and backup are additional overhead. Scoring with verification took 53.60 wall seconds, before the separate audit. These measures are not billed cost or a hardware-independent speed comparison.

Seed 503 had two OOM interruptions. Both open reservations (0002 and 0004) charged 180 seconds each, with **no refund**. The successful recovery used the installed jemalloc allocator and left 5.4073 seconds on the original ledger. Seeds 509 and 521 used that same process-local allocator throughout. There were no further observed memory kills. No model, optimizer, batch size, thread count, seeds or precision changed. The synthetic checks were not proof of invariance of all floating-point operations. [PR37 recovery evidence](https://github.com/maxxie114/sentiment-transformer-experiment/pull/37) · [PR38 terminal evidence](https://github.com/maxxie114/sentiment-transformer-experiment/pull/38) · [509 evidence](https://pub.hyperagent.com/api/published/pbf01MAVHE0NE_RXJPRPF0Y1MH9MFW/sst-depth-six-completion-509-v1.zip)

## Verification

| Record | SHA-256 |
|---|---|
| [Pre-fit protocol](evidence/depth/protocol.json) | `867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599` |
| [All-three freeze](evidence/depth/freeze.json) | `75bfe222ecb6e5697fd102fc4c9f2b39bceb4f401143bafd804ac671fa10a3d5` |
| [Report](evidence/depth/report.json) | `94b7e01583eb59cb92dd03f4abd9cfdb6ccda4f9310d474505de425a11a5ca2a` |
| [Receipt](evidence/depth/receipt.json) | `e8cf771df486aec377bf511d2f1d31f0542590052313ab449643c5f85ddc343d` |
| [Audit](evidence/depth/audit.json) | `dbbc033deac41d8ebc4173acefd62ef945ccb60ff04658b21f9dc0bdf1836bf3` |

The operator checked all 75 payload hashes and final model/optimizer/RNG states. The separate private audit rechecked **5,232 predictions** (2,616 new and 2,616 controls from existing caches) against stored logits and recomputed the published counts, losses and seeded resamples. The largest absolute discrepancy in log loss was below 8.1 × 10⁻⁸. This is an arithmetic implementation check, not an independent evaluation population.

Run from the extracted directory with the Python standard library:

```sh
sha256sum -c SHA256SUMS
python verify_depth_results.py
python -m unittest -v test_depth_report test_exposure
```

The public checker verifies the [75-record execution chains and ledgers](evidence/execution.json), input hashes, control identity, paired means and signed counts. It reconciles the independent audit's anonymous `+`, `-`, `0` changes in seed order 503/509/521 with a separate set of context-by-length tables. It cannot recover the model weights, private predictions, row order or original data from those counts.

As a numerical check, it convolves the empirical distribution of per-sentence net changes across seeds 872 times, in double precision. This gives supplementary discrete percentile endpoints **[−2.638, +0.038] pp** without private row order. The lower endpoint differs from the locked 20,000-draw interval by **one** seed–sentence decision (0.0382 pp), consistent with finite Monte Carlo variation. The locked interval is the reported result, not replaced by this diagnostic.

The additional generator `exposure.py` is supplied for operator review. It requires the verified private scoring caches, the pinned training token array, the original train/dev-only directory, the PR27 and pre-fit CPU environment and PR30's evaluator imports. Invoke only after the metric audit with `--parent`, `--branch`, `--cache`, `--sst`, `--tokenizer`, `--audit-sha` and a fresh `--out`. It does not perform model inference. The public tests use only synthetic inputs and the supplied aggregate evidence. Place this package in a new results directory; do not overwrite earlier sources or recovery reports.

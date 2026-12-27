# Type-context transfer on binary SST | Three paired seeds

**Removing part of the token-specific teacher direction did not improve average accuracy.** The three new students averaged **79.24%**, compared with **79.47%** for the original clean replay students. The locked difference was **−0.229 percentage points**, with a descriptive paired 95% interval of **[−1.414, +0.956] pp**. Mean log loss worsened from **0.6911 to 0.7249**. One seed improved on both metrics; two worsened on both. This is not an equivalence result or evidence against all forms of representation transfer.

The split is the **original, repeatedly reused 872-row binary SST development set**. No new independent validation is claimed. No original SST, IMDb or Yelp test file was opened. No model was promoted or released. Seed201 remains the fixed nominee for independent evaluation; v0.5 remains the deployment recommendation. The 90% defensible-evidence goal is unmet.

## Fixed endpoint comparison

Every row compares two three-block, width-256, randomly initialized students with the same seed-specific starting tensors, batch plan, random streams and learning rates. They use a pretrained WordPiece vocabulary and training supervision from a pretrained SST-2 DistilBERT. Neither student needs the teacher at inference. No learned control tensors initialized a treatment. Only the three new endpoints were scored; the existing replay predictions were reused by hash.

| Seed | Replay | Type-context | Δ pp | Corrected / newly wrong | Log loss: replay → treatment |
|---|---:|---:|---:|---:|---:|
| 503 | 695/872 · 79.70% | 702/872 · 80.50% | +0.803 | 46 / 39 | 0.6816 → 0.6705 |
| 509 | 694/872 · 79.59% | 685/872 · 78.56% | −1.032 | 40 / 49 | 0.6844 → 0.7495 |
| 521 | 690/872 · 79.13% | 686/872 · 78.67% | −0.459 | 36 / 40 | 0.7072 → 0.7548 |
| **Mean** | **79.47%** | **79.24%** | **−0.229** | **122 / 128 total** | **0.6911 → 0.7249** |

Net changes were +7, −9 and −4, giving 2,073 versus 2,079 correct seed–sentence decisions. The 2,616 decisions per condition are **not independent sentences**. At least one seed changed correctness on 183 of the 872 sentences. Only two sentences changed from wrong to right for all three seeds, and one changed the other way for all three. The mean log-loss change was +0.03386. [Locked report](evidence/context/report.json) · [Independent arithmetic check and anonymous change patterns](evidence/context/audit.json)

The primary estimate is the arithmetic mean of paired `context − replay` accuracy differences. Their sample SD was 0.939 pp. The prespecified percentile interval used 20,000 shared draws over normalized-sentence groups with NumPy RNG seed 20261230. All 872 keys were distinct. It conditions on the fitted models and does not address model selection across earlier experiments, seed sampling, upstream exposure or possible clustering by film or review. The earlier controls and earlier development findings were known before designing this study.

## What the experiment tested

The [PR40 design](https://github.com/maxxie114/sentiment-transformer-experiment/commit/065b027dcb10b0cadfacdf9113975a41918dc514) and [pre-fit archive](https://pub.hyperagent.com/api/published/pbf01MAVKWZYE_7HXGXPK2HQ8PJ7TJ/sst-type-context-prefit-v1.zip) specify a single change. In a five-fold **training-only** diagnostic, WordPiece identity predicted the teacher’s projected layer-3 content direction at mean cosine 0.814, versus 0.441 for one content-wide average. This is not classification accuracy or a fraction of variance explained. It suggested that a student could match much of the target without learning its context.

For each non-special content occurrence, let `u` be its unit projected layer-3 teacher vector, `S[w]` the sum of such vectors for its token ID, and `n[w]` that ID’s count. Training used `u − 0.90 × S[w] / (n[w] + 16)` in the inherited cosine loss. The fitted table used all 745,920 content occurrences from 66,215 genuine clean training rows, with no dev labels or tokens used to fit the table. The teacher’s class logits and upper-layer targets, lexical supervision, boundary tokens, model, optimizer and final gold-only phase stayed unchanged. The change perturbed decisions, but the high train-only lookup cosine did **not** translate into a reliable gain from subtracting the mean. Removing useful lexical evidence is one possible explanation; it was not isolated as a cause.

## Supplemental: where did the six-decision deficit occur?

After the audit, the [same aggregate diagnostic](evidence/exposure.json) as the preceding depth study was computed using existing caches, without another model pass. It is not an extra primary endpoint. Missing means no occurrence in the clean training contexts, **not** an unknown vocabulary item. Lexical training may still sample the ID. Each accuracy is the mean of the three seeds on that group.

| WordPiece context group | Sentences | Replay | Type-context | Net decisions across seeds |
|---|---:|---:|---:|---:|
| Every piece appeared in clean training | 560 | 81.25% | 81.55% | +5 |
| At least one piece absent | 312 | 76.28% | 75.11% | −11 |

Of the 83 sentences missed by all six endpoints, 51 were in the covered group. The missing-context group contains more long sentences. Standardizing both groups to the same pooled distribution of length bands (≤16, 17–32, 33–64 tokens) gives 79.97% vs 80.47% for covered sentences and 78.08% vs 76.68% for missing-context sentences, replay then treatment. These coarse strata do not control topic, difficulty, sentiment or related phrases. Do not use this post-hoc breakdown to choose checkpoints or claim a causal mechanism.

## Execution, checks and costs

All 15,246 updates finished: seven expansion passes, then four gold-only root passes, per seed. The 54 private states were checked against their payload hashes. The terminal traces were compared with the control at all 25 planned boundaries per seed, including the seven for which no separate checkpoint was saved. The operator also compared all 5,082 trace entries and learning rates per pair, and checked the final tensors against the saved model. Exact stochastic pairing does not mean identical gradients or hidden states.

| Seed | Segment wall, s | Process CPU, s | Charged / 1,500 s | Peak process RSS, MiB |
|---|---:|---:|---:|---:|
| 503 | 1,099.58 | 2,175.47 | 1,114.81 | 1,655.88 |
| 509 | 1,063.65 | 2,104.30 | 1,069.90 | 1,648.66 |
| 521 | 1,267.15 | 2,503.44 | 1,273.83 | 1,647.07 |

Seed 503 resumed at step 2,760 after a planned window boundary. All 61 reservations closed, with no time reset or new OOM. Aggregate segment wall time was 3,430.37 s versus 3,273.24 s in the original replay controls, on two CPU threads. All treatments together charged 3,458.54 s including setup, restore, training, checkpointing and export. Shared scans, the diagnostic, evaluations, archival and tests add overhead. These are not billing measures or a controlled speed benchmark.

[Parent evidence](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) · [First two seed records](https://pub.hyperagent.com/api/published/pbf01MAVPBVHY_50E8FGMERH0E9HFY/sst-type-context-training-503-509-v1.zip) · [All three execution records](evidence/execution.json)

| Evidence | SHA-256 |
|---|---|
| [Protocol](evidence/context/protocol.json) | `0797810f9223f9051acb62d4b7987ea12702ce7931b751e3ccf11b1cae4497be` |
| [Joint freeze](evidence/context/freeze.json) | `23259b37a82da1fbb8018b0726358908c61eb13179c87a95e9addc0a4c5c20bf` |
| [Report](evidence/context/report.json) | `b0affbaeb2216053441614107a38d523e3d151e9c6f50cbb1d814721eeb7436c` |
| [Receipt](evidence/context/receipt.json) | `b04c8bdc9ffd4c65798984ea10e4f676dd4faf5a5d6bbe32fc8bd4c9efd61b97` |
| [Audit](evidence/context/audit.json) | `bd5eec4e2d392002ce7a0d199d35a703c1224fa04b77634056c8b0f439210474` |

The locked private audit verified 5,232 integer predictions from saved logits (2,616 new, 2,616 reused) and reproduced counts, paired changes, log loss and the seeded intervals. Maximum absolute cross-entropy difference was below 8.1 × 10⁻⁸. This is an implementation check, not an independent data source.

## Offline public verification

Run from this extracted directory using the Python standard library:

```sh
sha256sum -c SHA256SUMS
python verify_context_results.py
python -m unittest -v test_context_report test_context_exposure
```

The checker verifies locks, ledger and record chains, trace hashes, all endpoint summaries and paired counts. It reconciles the anonymous correctness histograms with independently assembled exposure tables. As a supplemental numerical check, convolving the empirical group-change distribution 872 times yields **[−1.376, +0.956] pp** in double precision. The lower endpoint is one decision (0.0382 pp) above the seeded Monte Carlo value; the locked interval remains authoritative. Neither private tensors nor the original row order can be reconstructed from these summaries. `context_exposure.py` also includes an operator-only generator for the original private caches using the approved train/dev-only files, PR27, pre-fit and evaluator imports. It runs no neural inference.

Integrate as a new `experiments/type_context_v1/results-v1/` folder. Do not overwrite the PR40 lock, PR41 logs, original input checksum fields or any earlier report. No weights, per-row data or storage references are included.

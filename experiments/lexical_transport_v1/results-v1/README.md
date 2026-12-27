# One-axis lexical transport | original binary SST

**The full-coordinate update averaged 84.00% versus 83.72% for its unchanged parents.** This amounts to ten extra correct decisions across four correlated models, or 2.5 sentences per model. The primary change was **+0.287 percentage points**, with a descriptive paired 95% interval of **[−0.459, +1.061] pp**. Both updated variants reduced log loss for every parent, but the full teacher view did not outperform the 256-coordinate alternative on average.

These are **exploratory results on the repeatedly reused 872-row original binary SST development split**. They are not an independent held-out score, a model release, or evidence of a 90% system. Original SST, IMDb and Yelp tests remained sealed. The prior nominee seed201 and deployment recommendation v0.5 are unchanged.

## What was tested

The [pre-fit design, implementation and tests](https://pub.hyperagent.com/api/published/pbf01MAVW5BGN_FPFDQHQJKAQJEYZ3/sst-lexical-transport-prefit-v1.zip) fixed one treatment and a projection comparison. The [preceding training-only probe](https://pub.hyperagent.com/api/published/pbf01MAVW2HCG_QBA1E62RM6K1NFCD/sst-lexical-readout-v1.zip) saw 74 extra correct **training-fold** decisions from 768 rather than 256 teacher coordinates. That probe was teacher-exposed and its benefit did not carry over to the two Transformer variants here.

For each of the four [full-root L2-SP parents](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip), a regularized linear readout of input embeddings was fitted using only 6,047 labeled training roots. A separate readout was fitted on a pretrained [SST-2 DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13) vocabulary view, either all 768 coordinates or the leading 256 principal components. Each student embedding was moved halfway toward the teacher-view **scalar polarity score** along its own fitted direction. This is a single rank-one table update before rounding. The linear readouts are discarded. Each result remains one three-block, width-256 Transformer, without an extra classifier, ensemble or inference-time teacher.

The students descend from random initialization, not new random starts in this experiment. They inherit pretrained vocabulary and prior teacher supervision, and the new intervention uses teacher word-embedding features during training. No teacher parameter tensor was installed in a student. The parents share seed201 and were selected as an entire family after seeing earlier dev results. Neither the four parents nor the 3,488 paired decisions should be treated as independent observations.

## Endpoints, including regressions

Every count is out of 872. The parent columns are unchanged, hash-verified historical measurements. Full is primary; leading is the projection comparison. Log losses use natural logarithms (lower is better).

| Parent | Unchanged | Leading 256 | Full 768 | Log loss: unchanged / leading / full |
|---|---:|---:|---:|---:|
| Old 461 | 727 | 734 | 734 | 0.56862 / 0.55708 / 0.55758 |
| Broad 461 | 731 | 728 | 731 | 0.55941 / 0.54797 / 0.54817 |
| Old 467 | 731 | 736 | 733 | 0.57281 / 0.55965 / 0.56061 |
| Broad 467 | 731 | 734 | 732 | 0.56432 / 0.55225 / 0.55347 |
| **Mean** | **83.716%** | **84.060%** | **84.002%** | **0.56629 / 0.55424 / 0.55496** |

The highest observed endpoint was 736/872 (84.40%, leading, old 467). It was **not** the primary statistic or a new nominee. The same treatment lost three correct decisions on broad 461.

| Contrast | Fixed / lost | Δ accuracy (pp) | SD across parents (pp) | Descriptive 95% interval (pp) | Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Full − unchanged** | **39 / 29** | **+0.287** | **0.357** | **[−0.459, +1.061]** | **−0.01133** |
| Full − leading | 13 / 15 | −0.057 | 0.303 | [−0.459, +0.344] | +0.00072 |
| Leading − unchanged | 41 / 29 | +0.344 | 0.495 | [−0.373, +1.089] | −0.01205 |

Full vs unchanged corrected/lost 11/4, 8/8, 10/8 and 10/9 decisions in table order. The [report](evidence/transport/report.json) contains all 12 endpoints and all pair-level changes. The arithmetic mean across fixed parents was resampled using 20,000 common normalized-sentence group draws for all three contrasts, NumPy RNG 20270102 (872 distinct keys). Intervals condition on these models, ignore review dependence and do not adjust for repeated development-set use or earlier design choices. None excludes zero. Improved log loss is not evidence of improved calibration by itself.

## Where the models still agree

Only **34 distinct sentences** changed correctness in at least one full-vs-unchanged pair. Three were corrected for every parent and one regressed for every parent. A post-hoc [anonymous joint count](evidence/sharing.json) shows that 128 sentences were missed by all four unchanged models. Only nine of those were recovered by any of the eight variants; **119 sentences were missed by all twelve**. Conversely, 708 were correct for all twelve. This was computed from the already audited predictions without another model pass.

Even a hypothetical selector that always picked a correct binary decision whenever one was available among these fixed endpoints would get at most 753/872 (86.35%) on these rows. That is arithmetic, not a deployable result or a ceiling on other models. It applies only to picking among the existing hard decisions. No answers were used to train a routing rule. The result argues against spending the next experiment selecting among minor variants of the same backbone.

## Integrity and resource use

All eight constructed models were frozen together before any new scoring. Every non-token tensor and every token row below ID 104 remained identical. All 30,418 eligible rows changed in each variant. Relative Frobenius displacement was 7.87–7.89% for full and 8.49–8.51% for leading. The independent SVD reconstruction using the same training design differed by at most 2.96 × 10⁻⁸ elementwise. Closed-form fits have no iterative optimizer state. Construction and verification took 6.61 wall seconds (10.77 process CPU seconds; peak 813.47 MiB). Scoring recorded 11.01 wall seconds (19.50 process CPU seconds). These exclude source preparation, prior training, separate audits, tests and archival; no new external compute was used.

A separate arithmetic audit verified 6,976 new decisions and the 3,488 reused historical integer decisions, re-computed all contrasts and replicated the seeded intervals. All new argmaxes agreed; maximum new log-loss error was below 1.03 × 10⁻⁷. The earlier cache does **not** contain its original logits. Historical log losses were validated against the pinned earlier report, not recomputed or obtained by new inference. All private model files, caches and controls' prediction records were preserved in a round-trip verified bundle.

| Record | SHA-256 |
|---|---|
| [Protocol](evidence/transport/protocol.json) | `22e54a5d6e9fc667f9f08756a714b9b4529bd701a90e792859f11a3c5026052f` |
| [Joint freeze](evidence/transport/freeze.json) | `c2beed90a2d4eee08508c43b09a2b51d816382c9581185c9bce469a3229bad02` |
| [Report](evidence/transport/report.json) | `f873ebf12541c2a99649ad4901c22fedacae57ba3e0ba0c41d72090bc6c16403` |
| [Receipt](evidence/transport/receipt.json) | `be94d15e2accf349b3e3e4e0d36668e1ec02e151b77413decc91d3fbc489f949` |
| [Audit](evidence/transport/audit.json) | `f0e61fc38116e47e1ed2c7c7cae3e632583f72c160f31bc64e571c177d61d7fb` |

## Offline checks

```sh
sha256sum -c SHA256SUMS
python verify_transport_results.py
python -m unittest -v test_results
```

The standard-library verifier checks all metadata bindings, aggregate counts and losses, all three contrast tables, shared-error counts and the empirical bootstrap distribution by numerical convolution. The supplemental quantiles differ from the locked Monte Carlo values by at most one net decision (0.0287 pp); the locked intervals above remain authoritative. Optionally provide `--protocol PATH --parent-freeze PATH` to check the exact pre-fit protocol and earlier full-root freeze. The public results cannot reproduce private inference, original row ordering or weight construction without the pinned private assets. `sharing.py` has an operator-only generation mode using the earlier approved training/dev-only environment. Integrate as `experiments/lexical_transport_v1/results-v1/`. No text, labels, row predictions, learned parameters or private storage locations are included.

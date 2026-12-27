# Clause interaction transfer | the synthetic behavior transferred, SST accuracy did not

**The new students learned to react differently to “but” and “although” on reserved combinations. On real SST development sentences they averaged 81.42% correct, versus 81.77% for the interaction-ablated control and 83.37% for the unchanged parent.** The primary difference was **−0.344 percentage points** with a descriptive paired 95% interval of **[−2.122, +1.376] pp**. Neither continuation beats the parent. Do not promote either.

The two evaluations answer different questions. The **872 binary SST development sentences** have been reused many times. They are not independent validation. The **284 reserved synthetic pairs** have no human sentiment labels for the combinations and measure a model response, not accuracy. Their source roots were excluded from this continuation but historically exposed to upstream training. Original SST, IMDb and Yelp tests stayed sealed. Seed201 remains the independent-evaluation nominee, v0.5 the deployment recommendation, and the ≥90% defensible-evidence goal unmet.

## 1. Fixed outcome on original binary SST dev

| Shuffle | Zero interaction (`null`) | Full teacher (`true`) | Fixed / newly wrong vs null | Log loss: null → true |
|---|---:|---:|---:|---:|
| 557 | 713/872 · 81.77% | 712/872 · 81.65% | 33 / 34 | 0.48992 → 0.56711 |
| 563 | 713/872 · 81.77% | 708/872 · 81.19% | 32 / 37 | 0.46994 → 0.54324 |
| **Mean** | **81.77%** | **81.42%** | **65 / 71 total** | **0.47993 → 0.55517** |

The [unchanged parent](evidence/parent-report.json), `old-l2sp-461`, scored **727/872 (83.37%)** with log loss **0.56862**. Both new conditions reduced log loss relative to that historical value, but both made more wrong decisions. Lower loss is not itself proof of better calibration. The two null runs had the same correct count, not necessarily the same decisions.

| Contrast | Fixed / lost across shuffles | Mean Δ pp | SD pp | Descriptive 95% interval pp | Mean Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Full − null** | **65 / 71** | **−0.344** | **0.324** | **[−2.122, +1.376]** | **+0.07524** |
| Full − parent | 47 / 81 | −1.950 | 0.324 | [−3.670, −0.229] | −0.01345 |
| Null − parent | 39 / 67 | −1.606 | 0.000 | [−3.211, 0.000] | −0.08869 |

The primary comparison changed correctness for at least one shuffle on 84 distinct sentences, improving both shuffles on 23 and worsening both on 29. The same 872 rows are counted in both shuffles. Both start from the same previously trained weights, not independent random starts. Raw seed counts, precision and all secondary outcomes are in the [locked report](evidence/report.json).

The prespecified mean pairs by shuffle. All three contrasts share the same 20,000 resamples of 872 distinct normalized sentence groups, NumPy RNG seed 20270103. Intervals condition on these fitted models, not on new seeds, split selection, possible shared review ancestry, prior development tuning or new domains. The supplementary discrete convolution check differs from the seeded Monte Carlo bounds by at most one net decision across shuffles (0.0574 pp). It does not replace the locked intervals. There was no threshold fitting, seed selection or intermediate scoring.

## 2. Did the intended behavior change?

For an opposite-polarity source pair N and P, measure the signed sentiment score `s = tanh((positive_logit − negative_logit)/5)`. For each connective, `D` is half the difference between scores for N-then-P and P-then-N. Interaction **I = (D_but − D_although)/2** is zero for a token-bag classifier and cancels an order effect equal for both connectives on that score scale. Positive I is not a gold answer. “Both directions” counts pairs with D_but positive and D_although negative.

| On 284 reserved pairs | Mean I | Mean absolute distance from teacher I | Both directions |
|---|---:|---:|---:|
| Pretrained teacher | +0.50954 | 0 | 277 |
| Unchanged parent | +0.00516 | 0.50438 | 23 |
| Null 557 | −0.00517 | 0.51482 | 12 |
| Null 563 | −0.00753 | 0.51721 | 19 |
| Full 557 | +0.20603 | 0.33242 | 196 |
| Full 563 | +0.21382 | 0.32999 | 198 |

Full supervision moved mean I to **+0.20993** vs **−0.00635** under null. Mean absolute distance fell to **0.33121** vs **0.51601**. The change is clear in the artificial construction but did not improve the primary real-sentence metric. A learned response to this template could be a shortcut. Original source clauses can be fragments or about different films. Words such as “although” need not play the same role in authentic sentences. No human labels were transferred to the recombinations. Any inherited screen-eligibility flags in diagnostic records have no post-fit selection role.

## 3. Post-hoc check on natural sentences

On the 112 reused dev sentences containing the exact WordPiece “but” or “although”, full supervision gave **159/224** correct shuffle–sentence decisions vs **164/224** under null and **84/112** for the unchanged parent. On the other 760 sentences the totals were **1,261/1,520**, **1,262/1,520** and **643/760**, respectively. The split accounts for five of the six net losses in the primary contrast, but is small, chosen after scoring and does not identify a syntactic relation. It does not establish that learning the interaction caused these errors. [Cue counts](evidence/cues.json) were derived solely from saved predictions, not another inference pass.

## 4. What was held fixed

[Screen, PR48](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9e5fd0aac217af8f5cf8f82fc4e8de763c10398c) · [Pre-fit protocol, PR49](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8ef9099205ff7ac2f1f0a9fa9a8329da92342caf) · [Downloadable design and trainer](https://pub.hyperagent.com/api/published/pbf01MAVWRQH2_XG0MTSJWEZX62PAA/sst-clause-interaction-prefit-v1.zip) · [Original parent](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip)

All four arms used the same three-block parent with random-initialized lineage, pretrained WordPiece vocabulary and inherited SST-2 teacher knowledge. The [pretrained DistilBERT teacher](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13) supplied the same stored 4,532 training responses in both conditions. Each pass used the same 1,133 sets of four synthetic views plus 5,479 authentic gold training roots, excluding the 568 source roots for the reserved pairs. Only the target for the fourth orthogonal component changed: full interaction vs zero. The control encourages zero interaction and can alter target feasibility. Its gradients need not be as strong as the treatment's. No teacher or lexical add-on runs at student inference.

The token table stayed frozen. All 284 task traces and rates matched within each pair. The gradient norm exceeded one on 432/568 full updates vs 207/568 null updates. This is a possible optimization difference, not an identified cause. Each arm used four passes and a terminal-only endpoint. No model was chosen by the post-hoc slice.

| Arm | Charged / 360 s | Segment process CPU s | Peak process MiB | Norm >1 / 284 |
|---|---:|---:|---:|---:|
| 557 null | 108.93 | 213.74 | 878.55 | 102 |
| 557 full | 108.47 | 213.33 | 885.70 | 208 |
| 563 full | 107.00 | 211.71 | 888.45 | 224 |
| 563 null | 120.25 | 237.42 | 888.45 | 105 |

All 1,136 updates finished on two CPU threads, 444.66 charged seconds in total. All 24 reservations closed. Peak RSS is cumulative within a single process. Source validation, separate checkpoint checks, evaluation, archival and earlier screen costs are not all included in training time. [Training log](evidence/fit.log) · [Execution metadata](evidence/execution.json)

The operator verified all 16 optimizer payloads and terminal tensor equality before scoring. Two verified private archive parts contain the trained states with the immutable parent providing frozen parameters. The private [arithmetic audit summary](evidence/audit.json) covers 3,488 new SST predictions plus 872 previously cached parent predictions. The parent’s cross-entropy is pinned to the earlier report, not independently recomputed from unavailable historical logits. Maximum new log-loss discrepancy was under 4.81 × 10⁻⁸. The synthetic check covers six models × 284 sets × four variants = 6,816 distinct two-class vectors, with a separate scalar calculation. No new synthetic human accuracy was calculated.

## 5. Public verification

| Evidence | SHA-256 |
|---|---|
| [Protocol](evidence/protocol.json) | `15fac3c773c01132a048ddd880e8c17944cdcc8de568df82835ac831a5fc80f4` |
| [Joint freeze](evidence/freeze.json) | `6a8c87cb5c156b8316998b362a75cfac7c33bf49d29ce364cd975d2e7e69d592` |
| [Report](evidence/report.json) | `9943329127b5725a6ed5d5425134703dacdb38ea3afaa095f8d44c2348d0d07d` |
| [Receipt](evidence/receipt.json) | `e626cfe4c6a44eb0de69c6c6010383a5814f98ca72b788cb20460377d23fe05f` |
| [Audit](evidence/audit.json) | `7ab14fe7588b8908aa7d0068f40ca15a6c9286df53eb03e74c4acbd918269832` |

```sh
sha256sum -c SHA256SUMS
python verify_interaction_results.py
python -B -m unittest -v test_interaction_results
```

The verifier and 14 tests use the standard library. Optionally pass `--protocol PATH --screen DIRECTORY` to the verifier to compare the exact PR49 protocol and [PR48 screen records](https://pub.hyperagent.com/api/published/pbf01MAVWMRNT_SNDCR6Y3EZ1G43WW/sst-clause-interaction-screen-v1.zip). The public checker verifies chains, aggregate arithmetic and ledger carry; it cannot recreate the private tensors, per-row sequences or seeded bootstrap row order. The optional generator in `cue_counts.py` needs the authorized private train/dev-only environment, not external services. Preserve the earlier protocol bytes and checksum fields. Add this folder as `experiments/clause_interaction_v1/results-v1/`. No model, private identifier, raw text, gold vector or per-example response array is included.

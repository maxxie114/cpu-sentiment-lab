# Lexical priming on binary SST: stronger alignment, uncertain accuracy gain

**The extra vocabulary training nearly doubled the final alignment with the teacher, but the students averaged only three more correct sentences per seed.** Mean accuracy was **79.82% vs 79.47%** for the paired clean-replay controls. The primary difference was **+0.344 percentage points**, with a descriptive paired 95% interval of **[−0.917, +1.606] pp**. Mean log loss worsened from **0.6911 to 0.6979**. Eight of the nine net improvements came from one seed.

This is the same **repeatedly reused 872-sentence binary SST development set**, not independent held-out evidence. No original SST, IMDb or Yelp test inputs or answers were opened. No model is promoted or released. Seed201 remains the independent-evaluation nominee; v0.5 remains the deployment recommendation. The ≥90% defensible-evidence goal is unmet.

## Fixed comparison

| Seed | Replay correct | Primed correct | Δ pp | Fixed / newly wrong | Log loss, replay → primed |
|---|---:|---:|---:|---:|---:|
| 503 | 695/872 · 79.70% | 696/872 · 79.82% | +0.115 | 47 / 46 | 0.6816 → 0.6954 |
| 509 | 694/872 · 79.59% | 702/872 · 80.50% | +0.917 | 50 / 42 | 0.6844 → 0.6835 |
| 521 | 690/872 · 79.13% | 690/872 · 79.13% | 0.000 | 43 / 43 | 0.7072 → 0.7148 |
| **Mean** | **79.47%** | **79.82%** | **+0.344** | **140 / 131 total** | **0.6911 → 0.6979** |

There were 2,088 correct decisions vs 2,079 across the same 2,616 seed–sentence pairs. These are **not** 2,616 independent examples. At least one seed changed correctness for 197 sentences; 87 had a net gain across seeds, 85 a net loss, and 25 had offsetting changes. Only two sentences were corrected by all three seeds and two regressed in all three. The paired sample SD across seeds was 0.500 pp. Mean cross-entropy change was +0.006866 (lower is better). [Locked report](evidence/prime/report.json) · [Arithmetic audit](evidence/prime/audit.json)

The locked primary statistic is the mean of the three paired primed-minus-replay accuracy differences. We used 20,000 shared resamples of normalized-sentence groups (872 distinct keys; NumPy default RNG seed 20261231). The descriptive percentile interval conditions on the trained models. It does not account for the accumulated development-set reuse, possible review-level dependence, upstream exposure or selecting this experiment after seeing earlier results. The interval is compatible with a modest loss or gain, not proof of equivalence. No checkpoint, decision threshold, seed or new data split was selected by score.

## Intervention and manipulation check

Each new student began with the same random tensors as its seed-matched three-block, width-256 control. We first trained just its 30,418 eligible input embedding rows, IDs 104–30,521, with 12 full-batch SGD steps at rate 0.06. Each step minimized the sum of cosine distances to the existing projected teacher word embeddings. The analytic update was checked against autograd. No teacher parameter tensor was assigned to the student. However, the primed students entered sentence training **after extra pretrained supervision and compute**. This is not training without pretraining and not a pure timing comparison.

Both arms use a pretrained WordPiece vocabulary, training-only logits and feature supervision from [SST-2-fine-tuned DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13). They use the same clean training roster, teacher-only clean replay views, dropout streams, learning rates, 4,830 expansion updates and 252 gold-only root updates. There is no type-context adjustment, teacher or ensemble at inference. [Original training source](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) · [Pre-fit design, source and tests](https://pub.hyperagent.com/api/published/pbf01MAVR7R04_J4355GXJER11KJJW/sst-lexical-prime-prefit-v1.zip) · [Preceding train-only diagnostic](https://pub.hyperagent.com/api/published/pbf01MAVR3K2W_6JM8KMZF34HCCATC/sst-lexical-transfer-diagnostic-v1.zip)

The vocabulary-wide mean cosine rose from approximately zero to 0.7234 during priming. The distinct, prespecified check below weights token types by their **745,920 clean training positions**, excluding boundary tokens and padding. It measures alignment, not sentiment accuracy. Values are replay → primed.

| Seed | First task pass (690) | Expansion end (4,830) | Endpoint (5,082) |
|---|---:|---:|---:|
| 503 | 0.1542 → 0.7317 | 0.3632 → 0.7331 | 0.3623 → 0.7316 |
| 509 | 0.1761 → 0.7330 | 0.3939 → 0.7312 | 0.3935 → 0.7302 |
| 521 | 0.1605 → 0.7352 | 0.3592 → 0.7329 | 0.3588 → 0.7314 |
| **Mean** | **0.1636 → 0.7333** | **0.3721 → 0.7324** | **0.3715 → 0.7311** |

The higher alignment persisted in every run. The evidence does not show that poor lexical alignment alone explains the task gap. Higher cosine in a particular coordinate system can coexist with less useful sentence-level predictions.

## Post-hoc coverage check

[Anonymous contingency tables](evidence/exposure.json) were assembled from already audited prediction files, with no model pass. The split is by whether any content WordPiece had zero occurrences among the 66,215 clean training rows. An absent ID need not be out of vocabulary: the lexical objective can train it. This analysis was not the primary comparison.

| Group | Sentences | Replay | Primed | Net across three seeds |
|---|---:|---:|---:|---:|
| All pieces observed in clean training text | 560 | 81.25% | 81.01% | −4 |
| At least one piece absent | 312 | 76.28% | 77.67% | +13 |

Both conditions missed the same 89 sentences across all six endpoints, including 57 from the fully covered group. Standardizing the two groups to the pooled proportions of ≤16, 17–32 and 33–64 token sentences yields 79.97% → 79.88% in the covered group and 78.08% → 78.93% in the missing group. Length bins do not control difficulty or topic. These descriptive differences do not establish a subgroup benefit or justify routing examples between models.

## Execution and reproducibility

| Seed | Training segment wall s | CPU s | Charged s / 1,500 | Peak process MiB | Norm >1, expansion / roots |
|---|---:|---:|---:|---:|---:|
| 503 | 1,074.98 | 2,130.97 | 1,078.07 | 1,621.91 | 3,228 / 8 |
| 509 | 1,096.76 | 2,173.81 | 1,099.70 | 1,605.67 | 3,261 / 4 |
| 521 | 1,115.46 | 2,209.61 | 1,121.63 | 1,638.12 | 3,182 / 3 |

All 36 lexical steps and 15,246 downstream steps completed on two CPU threads. All 31 reservations closed. The single planned stop after seed 521 step 1,380 preserved the pre-phase and timer; priming was not reapplied. Aggregate segment wall was 3,287.21 s vs 3,273.24 s for the earlier controls. The treatment charged 3,299.40 s including setup, recovery, training, checkpointing and export. Shared verification, scoring, tests and archival are additional overhead. These observations are not a controlled speed comparison or a billing estimate.

The operator verified the 24 private optimizer payloads, all 75 paired trace prefixes, every task-step stochastic trace and rate, and terminal tensors and RNG. Four initial and two final recovery ZIPs were verified from private downloads. A shell import-path error after terminal extraction was corrected **before** any freeze or scoring; no training, priming, freeze or inference was repeated. [First two training records](https://pub.hyperagent.com/api/published/pbf01MAVTGF2S_JP3WQHQ7FHXXR79D/sst-lexical-prime-training-503-509-v1.zip) · [All execution summaries](evidence/execution.json) · [Frozen parent](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip)

After the joint freeze, the evaluator computed 2,616 new predictions and reused 2,616 control predictions by hash. A separate arithmetic audit checked every integer argmax, endpoint, paired statistic and seeded interval. The maximum absolute log-loss discrepancy was below 8.1 × 10⁻⁸. The public checker also computes the quantiles by discrete convolution from the anonymous sentence-change histogram. The resulting endpoints agree with the locked Monte Carlo interval to the reported precision. This is numerical verification, not independent data.

| Record | SHA-256 |
|---|---|
| [Protocol](evidence/prime/protocol.json) | `7325816fd3b85b58c963db764bf154c45079937760ecf97ed8175a731ded6753` |
| [Freeze](evidence/prime/freeze.json) | `f6288a405b86e32f37ff83e348398d3425917c0ef1bdb3e91352a60efb8c20d1` |
| [Report](evidence/prime/report.json) | `2ddf24df66d2f8dc8081752a37f110096f393555acf8720de51641fe0a2afb08` |
| [Scoring receipt](evidence/prime/receipt.json) | `aee0a4966d7524e242fd738916f63af00781fb189d45f51e071a68fd4f8d77e5` |
| [Audit](evidence/prime/audit.json) | `f850a424e916153e881d561d14d8a78de307138c885da4cf1c2b0fd91b35b675` |

Run offline from this directory with the Python standard library:

```sh
sha256sum -c SHA256SUMS
python verify_prime_results.py
python -m unittest -v test_prime_report test_prime_exposure
```

The verifier checks receipt links, ledger carry, priming paths, trace references, interval inputs, aggregate accuracy and loss arithmetic, and reconciles the subgroup counts with the original paired counts. The private-only generator in `prime_exposure.py` needs the inherited operator environment and approved train/dev files. Private training arrays, models, labels, logits, ordered predictions and storage references are not included. Public aggregate checks cannot reconstruct them. The protocol and all six parent files are byte-identical to earlier releases; the first two execution records retain their original content. Integrate additively under `experiments/lexical_transfer_v1/results-v1/`, preserving earlier evidence including original input digests.

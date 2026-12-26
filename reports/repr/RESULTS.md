# CPU representation transfer — measured results

**Pre-test selected deployment student on the previously used test:** `imdb-transfer-s17`, **82.76%** (1507/1821); 90% goal not reached. Checkpoint selection used SST dev before test; this is a secondary evaluation, not fresh validation.

The primary random-init representation student `feature-s17` scored **81.71%**. Representation distillation did not establish an improvement in test accuracy against matched CE: **+1.15 pp**, paired 95% interval **[-0.55, +2.80] pp**.

## Every attempted run

| Run | Status | Best phase / epoch | Internal acc. | SST dev acc. | Dev CE | Updates | Fit seconds |
|---|---|---|---:|---:|---:|---:|---:|
| feature-s17 | Complete | expanded / 6 | 92.94% | 80.16% | 0.728 | 5,082 | 829.7 |
| ce-s17 | Complete | root / 4 | 90.86% | 77.18% | 0.685 | 5,082 | 683.6 |
| logit-s17 | Complete | root / 2 | 90.74% | 77.98% | 0.821 | 5,082 | 660.4 |
| feature-s29 | Complete | expanded / 7 | 92.71% | 78.90% | 0.825 | 5,082 | 736.0 |
| ce-s29 | interrupted | — | — | — | — | — | — |
| ce-s29 | Complete | expanded / 7 | 90.97% | 78.90% | 0.607 | 5,082 | 675.6 |
| sst-replay-s17 | Complete | transfer / 1 | 92.71% | 81.42% | 0.753 | 586 | 89.6 |
| imdb-transfer-s17 | Complete | root / 2 | 92.94% | 81.65% | 0.678 | 586 | 122.6 |

[Complete attempts](attempts.json) · [Internal validation curves](internal-curves.svg) · [SST dev metrics](dev.json).

Each primary arm had 7 expanded epochs and 4 root epochs. The feature cache covered 66,215 train rows (66,215 expanded + 0 root-only); 6,047 train roots were available for consolidation and 864 separate train roots for internal selection. Seed 17 is the predefined primary matched cohort. Seed 29 is an independent replication; its checkpoints were eligible for the separate best-dev deployment selection but not for the seed-17 attribution comparison.

Optional auxiliary continuation eligible: **False**. Estimated 543.4 s, 2931.9 s available at gate; rule requires below 89.00% internal accuracy and at least 1250 s (or a larger measured estimate).

## Separately selected deployment candidate

`imdb-transfer-s17` was selected before test by best SST dev accuracy (81.65%), then macro-F1, then immutable run name, among internally selected completed checkpoints. Its pre-frozen test evaluation (`continuation`) was **82.76%** (1507/1821). This deployment selection carries added dev selection optimism and does not change the seed-17 primary comparison. See the [pre-dev deployment rule](deployment-protocol.json).

A [timestamped pre-dev amendment](amendment.json) at 2026-12-26T21:13:28Z acknowledged that the internal roots came from the teacher’s upstream SST training distribution. The exploratory replacement gate used the best actual core SST dev result: 80.16% (`feature-s17`). Eligible: **True**, with 3010.9 s remaining and 603.4 s projected. Continuation advanced to test: **imdb-transfer-s17**. No core run, code, selected checkpoint or core metrics were replaced.

IMDb branch used 22,000 unlabeled, exact-deduplicated movie review snippets from the pinned unsupervised file (feature preparation 217.8 s).

## Exploratory train-only feature diagnostic

The [post-core-dev protocol](refinement-protocol.json) reserved one bounded matched refinement, with a train-only diagnostic gate. 2559.5 s remained after the IMDb comparison; the matched refinement was projected at 450.4 s, excluding the final test reserve. Eligible: **False**.

On 2,048 separately sampled training rows, weighted cosine loss was **0.5107** for a per-layer constant mean and **0.1626** for the trained feature heads. The mean was fit on 4,096 disjoint train rows. Per-layer numbers are in [the diagnostic record](refinement-decision.json).

Refinement skipped: No strong train-only mean-matching evidence.

## Frozen secondary evaluation

Freeze SHA-256: `a07112b0f444fdcc755087dd57245c823b509d6cd175a345a24f045679410ee7`.

| Frozen arm | Correct | Accuracy | Macro F1 | Wilson 95% accuracy interval |
|---|---:|---:|---:|---|
| ce | 1467/1821 | 80.56% | 0.8056 | 78.68%–82.31% |
| continuation | 1507/1821 | 82.76% | 0.8274 | 80.95%–84.42% |
| feature | 1488/1821 | 81.71% | 0.8170 | 79.87%–83.42% |
| logit | 1454/1821 | 79.85% | 0.7984 | 77.94%–81.63% |

| Contrast | Difference (pp) | 95% paired bootstrap (pp) | A alone correct | B alone correct |
|---|---:|---:|---:|---:|
| continuation − ce | +2.20 | [+0.55, +3.84] | 144 | 104 |
| continuation − feature | +1.04 | [+0.05, +2.03] | 54 | 35 |
| feature − ce | +1.15 | [-0.55, +2.80] | 133 | 112 |
| feature − logit | +1.87 | [+0.22, +3.51] | 133 | 99 |
| logit − ce | -0.71 | [-2.25, +0.82] | 96 | 109 |

Earlier KD student **79.96%**, matched scratch **80.29%**; same teacher historical **90.94% dev / 92.26% test**. These are historical rather than paired comparisons for this stage. No teacher reevaluation or post-test tuning. This is a repeatedly used split and retains two previously documented original train–test duplicate groups. Different architectures and training membership prevent attribution to a single design choice across stages. Intervals condition on the selected checkpoint and treat rows as independent; near-duplicates and upstream teacher exposure were not ruled out.

## Timing and checks

- Teacher probe: 256 rows in 2.346 s; projected 606.8 s.
- Base teacher feature preparation: 404.1 s wall (shards 386.8 s); 322.2 MiB on disk, mapped on demand.
- Student update loops across core and continuation runs: 3797.3 s. Core training/selection/freeze wall: 3785.0 s (includes student throughput check, validation and reload). Amended decision/training/freeze: 451.4 s, including any auxiliary cache. Optional diagnostic/refinement/freeze: 9.9 s.
- Secondary evaluation: 9.8 s. Total stage runtime: **77.68 minutes** (4660.9s); peak process RSS 2510.7 MiB. CPU only, two threads, 4 GiB.
- [Offline tests](offline-tests.log) · [Detailed protocol](../../docs/repr/PROTOCOL.md) · [Model card](../../docs/repr/MODEL_CARD.md).

The background process ended at a session boundary before CE seed 29 completed an epoch or saved a checkpoint. Only that unfinished replication was restarted from the same random seed and locked schedule; the four completed runs were not rerun. The budget carries a conservative **3078 s** charge for pre-resume core wall time, including the interruption gap. See [interruption record](interruption.json).

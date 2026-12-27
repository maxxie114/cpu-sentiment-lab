# Instance-level contrastive continuation: adaptive exploratory result

## Decision and scope
Two new CPU-trained Transformer continuations compared an instance-level contrastive objective with existing self-anchor and supervised-contrastive continuations. This study was **planned after seeing previous repeatedly reused SST dev results**. No original SST, IMDb, or Yelp test answer was opened, and the reported dev set is not fresh held-out evidence. The original seed-201 candidate stays fixed for the already-planned independent evaluation; the published deployment recommendation remains unchanged. No claim of 100% accuracy is supported.

The starting Transformer was randomly initialized in its lineage but inherits supervision from pretrained SST-2 DistilBERT and uses a pretrained WordPiece vocabulary. It is not pretraining-free.

## Matched results on repeatedly reused SST dev

| Seed | Instance continuation | Prior self-anchor control | Instance − control, percentage points (paired grouped 95% interval) | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 401 | 729/872 (83.60%) | 731/872 (83.83%) | −0.23 [−0.92, +0.34] | 3 / 5 |
| 409 | 733/872 (84.06%) | 727/872 (83.37%) | +0.69 [0.00, +1.38] | 8 / 2 |

The exploratory model nominated by historical train-internal accuracy then CE **before this dev scoring** was instance-409. Its 84.06% is a reused-dev score, not a new test score, and it does not replace seed-201 for the already-planned independent evaluation. The different seed directions, many prior adaptive experiments, and descriptive conditional intervals prevent a credible claim of generalization improvement.

Secondary references, also already observed before this study: prior supervised-contrastive scores were 729/872 (seed 401) and 724/872 (seed 409). Instance − supervised-contrastive was 0.00 pp [−0.69,+0.57] and +1.03 pp [+0.23,+1.83], respectively. These are post-selection, repeatedly reused-dev comparisons, not independent confirmatory findings.

## Methods and compute
Each instance model started from the unchanged seed-201 model and used the same 6,047 historical train roots, corresponding seed-specific batches, 63 updates, two dropout encoder passes, AdamW configuration, gold-label CE and frozen-student KL anchor as its paired control. It added 0.1 × instance InfoNCE at temperature 0.3 on the normalized 768-dimensional CLS/mean/max preclassifier features. Only a sentence's two dropout views form an instance positive; other sentences are negatives, including potentially semantically similar/same-label examples. This risks false negatives. The original [SimCSE paper](https://aclanthology.org/2021.emnlp-main.552/) motivates the dropout-view representation objective but does not demonstrate a gain for this student or task.

Encoder passes and updates match, but the added matrix and backward step mean **additional FLOPs**. Recorded arm wall times (including historical internal scoring and bundle saving) were 48.37/52.04 s for instance 401/409 versus 50.60/45.85 s for earlier controls; these separately recorded runs do not isolate overhead. Peak process RSS at completion was 2268.62/2340.61 MiB versus 2290.50/2369.93 MiB; those are cumulative process peaks, not per-arm allocations. All final optimizer-state model tensors exactly match their corresponding frozen model bundles after 63 updates.

## Post-hoc geometry
On the historical repeatedly used 864-root train-internal split, after dev scores, pooled class-centered variance effective rank was 7.23/7.26 for instance 401/409; 5.63/5.64 for controls; and 4.92/4.94 for supervised-contrastive variants. Overall centered effective ranks were 4.13/4.11, 2.18/2.18 and 1.94/1.93 respectively. These numbers describe concentration of variance in specific representations; they do not prove information retention, establish causation, or measure fresh generalization. Full definitions and results are `instance_geometry.py` and `geometry.json`.

## Safety, provenance and tests
PR #18 merge `a4bcb5a6f2f6bb12ba5a2fe3dd4545e69bb672b5` and its inherited `supcon_root.py`, `supcon_geometry.py`, `supcon_within.py`, `rdrop_continuation.py`, and `anchor_ablation.py` were verified byte-for-byte against this isolated study. This is an **additive overlay**, not a full PR #18 checkout; never replace prior files with the older local baseline.

Before any training, an initial audit-only attempt incorrectly inherited wording saying pair masks use gold labels. The implemented instance objective did not use labels for pairing. The misleading note was corrected, the audit-only files and exact original source were preserved as `historical/instance-run-audit-v1`, and training started under a fresh isolated lock. No training or scoring occurred in the superseded audit-only directory.

Offline suite after completion: **82 passed**. Tests cover contrastive numerical stability, view/order permutation invariance, label independence, same-label negatives, zero-weight update equivalence, path-overlap refusal, and representation geometry. All new model checkpoints, code, predictions, audit, lock, freeze, training logs, and exact recovery instructions accompany this release. The earlier SupCon and consistency release archives and negative findings remain unchanged.

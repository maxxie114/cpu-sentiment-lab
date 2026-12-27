# New-seed instance-contrastive replication: exploratory result

## Summary
Two new continuation/dropout seeds were compared in four matched CPU training arms, all starting from the **same** previously frozen random-201 Transformer. The two sham controls also computed the full instance-contrastive graph with coefficient zero; treatment coefficient was 0.1. The arms were frozen only after matching per-batch pre-forward RNG traces within each seed pair. The study was designed after earlier dev results, and all scores below use the original **repeatedly reused SST development set**, not a fresh held-out set.

| Seed | Instance loss | Sham | Instance − sham | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 419 | 728/872 (83.49%) | 728/872 (83.49%) | 0.00 pp | 5 / 5 |
| 421 | 731/872 (83.83%) | 729/872 (83.60%) | +0.23 pp | 6 / 4 |

The predeclared primary mean difference is **+0.11 percentage points**, with descriptive normalized-sentence-group bootstrap 95% interval **[−0.46, +0.69] pp**, conditional on these two continuation seeds and this reused corpus. It spans zero and does not establish an improvement. These are not independent model initializations: all four descend from fixed seed201. The exploratory treatment nominee was instance-421, chosen on reused historical train-internal metrics before dev scoring. It **does not** replace seed201 for the already-planned independent evaluation or change the published deployment recommendation.

## Provenance and resource checks
- No original SST, IMDb, or Yelp test inputs or answers were opened. The original dev texts and labels are read during historical data preparation; dev texts exclude overlap, and no dev scores/labels enter model fit or train-internal freeze ranking. Do not call the data pipeline zero-dev-access.
- The model started with random Transformer initialization historically, but inherited supervision from pretrained SST-2 DistilBERT and uses a pretrained WordPiece vocabulary; it is not pretraining-free. Both new continuation seeds start from the same already-trained checkpoint.
- Anchor cache SHA256 `9996906496b6cb7c9b488b659f6dd3f5cdb16242f9a1b7d7ebe0bb5c55466b98` was verified against the independently SHA-verified earlier consistency source archive, not just an unsigned sidecar. Frozen study SHA256 `eb323e0c7b5b259069477f68dc9d5f71203f0b01ccbcacd4c7757145bd234b51`.
- Arm wall times, including train-internal scoring and bundle saving: sham419 52.19 s, instance419 49.92 s, sham421 50.66 s, instance421 53.22 s. Peak process RSS readings at completion: 2262.24, 2400.95, 2449.76 and 2449.76 MiB respectively; peak RSS is cumulative for the process. Both arms execute the same loss graph but exact compute equality was not independently profiled.
- All four terminal model tensors matched their optimizer/RNG checkpoint tensors after 63 updates. Pretrain and post-training offline suites both **92 passed**. Source integrity, writer exclusivity, checkpoint identity, paired RNG, freeze binding, interrupted bundle/prediction recovery and independent anchor pin are tested.

## Representation analysis
Post-hoc on the reused historical train-internal split, pooled class-centered effective rank was **7.288 / 7.348** for instance419/421 versus **5.622 / 5.724** for sham419/421. This describes variance concentration, not proof of useful information retention, causation, or fresh generalization. Full geometry output and code are included. [SimCSE](https://aclanthology.org/2021.emnlp-main.552/) provides background on dropout-view contrastive objectives; its benchmarks do not validate this small sentiment student.

## Delivery
This is an additive source overlay against merged PR #19 `aa815c07f3b5053ba3278527ecf9080bb2fc43f4`; the inherited core modules were independently verified byte-identical to that commit. Do not replace the repo with a stale local whole-tree snapshot. Preserve all prior published results and negative findings; source, evidence, code review fixes, frozen models, optimizer states, manifest and exact handoff are supplied separately.

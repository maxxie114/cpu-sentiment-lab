# Matched train-tree triple composition: binary SST exploratory result

## Main result
This adaptive continuation tested genuine parent–left/right-child relationships against grade-matched, root-disjoint swapped sibling pairs. Both arms used the **same random-initialized-lineage seed-201 Transformer**, same binary output, same ordered train inputs, root and node CE losses, student anchor and paired dropout RNG trace. Five-grade SST **training** labels supplied only an auxiliary ordinal relationship; no pretrained student or five-class benchmark replaced the binary primary task. The student inherits pretrained SST-2 DistilBERT supervision and a pretrained WordPiece vocabulary, so is not pretraining-free.

| Continuation seed | True siblings | Swapped siblings | True − swapped | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 449 | 728/872 (83.49%) | 726/872 (83.26%) | +0.23 pp | 2 / 0 |
| 457 | 730/872 (83.72%) | 730/872 (83.72%) | 0.00 pp | 1 / 1 |

These are scores on the **original repeatedly reused SST development set**, not a fresh validation/test. The predeclared mean true-minus-swapped difference was **+0.11 percentage points**, with descriptive normalized-sentence grouped bootstrap 95% interval **[−0.11,+0.34] pp**, conditional on these two continuation seeds and this repeatedly used corpus. The adaptive result does not establish an improvement. The train-internal rule nominated true-457 before dev scoring, but the existing seed201 remains fixed for its already-planned independent evaluation and the published deployment recommendation remains unchanged. No original SST, IMDb or Yelp test inputs or answers were opened.

## What was held constant and what changed
The v2 train-only data audit matched all 8,544 original five-grade roots by canonical text+grade multiset, excluded 20 rows in ten ambiguous normalized-root groups, excluded internal and fine/binary dev endpoint texts, and selected 1,024 nontruncated triples in 512 exact grade-matched disjoint-root blocks. All 6,047 replay roots belong to the existing train cohort. The original phrases' grades reflect human judgments of isolated phrases, not necessarily context-sensitive sentence labels. The relation sign `2*g_parent−g_left−g_right` is an ordinal proxy, not a calibrated probability or new human label.

For each block, both arms forward the same ordered parent, left, right and root examples. Only the assignment inside the ordinal relation loss is swapped; no extra model or inference-time parser is used. Each arm has 64 updates, one CPU thread and the same seed-specific plan. Pre-forward dropout RNG traces matched exactly within both seed pairs. Additional losses are auxiliary training constraints; they do not change the binary primary metric. See `SST_COMPOSITION_TRIPLES.md` for complete schedule and predeclared design.

Recorded elapsed seconds including train-internal scoring and bundle saving: swapped449 50.88, true449 54.25, swapped457 51.58, true457 49.27. Cumulative process peak RSS at completion: 1621.91, 1661.18, 1661.18 and 1661.18 MiB. These separate timings are descriptive, not controlled profiling.

## Post-hoc training relation probe
This diagnostic evaluates the **same 1,024 training triples** used by both arms, after reused-dev scoring. It is not a held-out relation test or model-selection rule. Fixed seed201 satisfied the ordinal-sign proxy on 800/1,024 true relations and 782/1,024 swapped relations. True449/true457 satisfied 818/817 true relations; swapped449/swapped457 satisfied 817/819 true relations. Mean softplus losses and model hashes for both pairings are in `train_relation_probe.json`. The starting model already differed on true versus swapped training relations; the near-equal trained true-relation counts do not prove compositional generalization or rule out different errors.

## Audit, source and tests
Before training, a safety review strengthened canonical-text root alignment, ambiguous-root exclusions and exact-directory/symlink checks. The first aggregate-only audit source and JSON are preserved as `historical/composition-audit-v1`; no model was trained or newly dev-scored using that version. V2 triple digest is `be0641b162b7380ab863f6582fa31c692ec1ca37e159d2198abf82165d0b914a`. Freeze SHA256 `c97c030c981bd1ac7c8041d3a466252a8dc9c381678b0236f046806b99604523`.

**106 offline tests passed** after training. All sixteen separately SHA-bound optimizer/RNG checkpoints were verified; all four final checkpoint model tensors exactly equal their frozen model bundles. Source dependencies were verified byte-for-byte against merged PR #21 `cc72e3eb486351b0b58f19096222b43c459eac0c`; this delivery is an additive overlay, not a replacement old-tree checkout. Exact recovery instructions and all checkpoint states accompany the manifest. Raw SST tree text is **not** redistributed; the recovery guide gives pinned train-only mirror URLs and checksums. No fresh human-labeled independent evaluation has been produced.

Background: the original SST tree and phrase labels are described by [Socher et al. (2013)](https://aclanthology.org/D13-1170/). This ablation does not claim to replicate that paper or establish the generality of a compositional model.

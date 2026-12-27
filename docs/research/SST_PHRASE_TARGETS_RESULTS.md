# Gold versus pretrained-teacher targets on matched SST train phrases

## Result and scope
On the **original repeatedly reused SST development set**, the two matched continuation seeds gave opposite directions:

| Seed | Gold target | Teacher target | Gold − teacher | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 461 | 732/872 (83.94%) | 730/872 (83.72%) | +0.23 pp | 4 / 2 |
| 467 | 727/872 (83.37%) | 731/872 (83.83%) | −0.46 pp | 2 / 6 |

The predeclared mean gold-minus-teacher difference is **−0.11 percentage points**, with a descriptive normalized-sentence-group bootstrap 95% interval **[−0.52,+0.29] pp** conditional on these two continuation seeds and the reused dev corpus. It does not establish either target as better. This was an adaptive exploratory follow-up after many previous dev analyses, not independent held-out validation. The reused historical train-internal rule nominated gold-467 before the new dev scoring; it does **not** replace the fixed seed-201 candidate for the already-planned independent evaluation or change the published deployment recommendation. No original SST, IMDb or Yelp test inputs or answers were opened.

The primary model remains the original binary-output Transformer with a historically random initialization. It inherits pretrained SST-2 DistilBERT supervision and uses a pretrained WordPiece vocabulary; it is not pretraining-free. There is no pretrained student substitution, new evaluation dataset, or five-class primary metric.

## Matched design and limitations
The same **603 negative and 603 positive** naturally human-labeled train-tree phrases were selected without model predictions from the previously locked 1,024 train triples. The selected cohort excludes normalized replay-root overlap and neutral/conflicting phrase groups **within the chosen triple endpoints**, not every possible contradictory occurrence in the entire corpus. Phrase IDs retain train-root, role and original grade for reproducibility; raw corpus text is not redistributed. The upstream cohort uses the frozen student's WordPiece token-length cutoff, so 'model-free selection' means no model *scores*, not tokenizer independence.

Gold and pretrained-teacher targets use the same temperature-2.5 capped-margin KL: the gold binary label maps to fixed margin ±5, and teacher margin is clipped to ±5. This varies the full soft target distribution, including confidence and occasionally polarity, not direction alone. After the model-independent phrase selection, the teacher disagreed with gold on **14/1,206** selected training phrases; this count did not affect selection. The teacher was itself fine-tuned on SST-2, so train-set agreement is not independent evidence of teacher quality. Both arms in each seed used the same original phrase/root inputs, both target-loss graphs, dropout RNG trace, 38 optimizer steps, root CE+frozen-student-anchor objective and one CPU thread. Both endpoints were frozen and paired RNG traces verified before reused-dev scoring.

## Post-hoc training-fit probe
The following is measured **on the same 14 teacher-disagreement training phrases used for fit**, after dev scoring. It is not a held-out metric, new human annotation, model-selection criterion or evidence of improved generalization. The fixed seed201 matched gold on 7/14. Gold-461/467 matched gold on 8/14 and 9/14; teacher-461/467 matched gold on 6/14 and 5/14. The tiny, selected, trained-on slice can show fitting direction but cannot establish which target generalizes. Full aggregate training-target fit metrics appear in `train_target_probe.json`.

## Audit, compute and preservation
Initial selection audit v1 identified 668 candidates/class; before teacher inference or training, an independent review led to a conservative amendment excluding all exact normalized root-replay overlaps. V1 source and audit are preserved as `historical/phrase-audit-v1`; the final v2 cohort has 603/class and 130 replay-root-overlap groups excluded. An independent code reviewer caught a truncated teacher-metadata digest before training; it was corrected and a full-SHA256-format test added. A separate review found no further blocker.

Recorded wall seconds including train-internal scoring and saving were teacher461 28.11, gold461 29.52, teacher467 31.77, gold467 30.40. Cumulative process peak RSS was 1318.43, 1354.88, 1355.57 and 1396.43 MiB, respectively; these are not per-arm allocations or exact CPU-cost profiles. All paired pre-forward dropout RNG traces matched. All **12** separately SHA-bound optimizer checkpoint payloads verified; all **four** final checkpoints exactly match their frozen model tensors. **112 offline tests passed** before and after training.

Composition source dependency matches merged PR #22 `258e6c557e92dc7ed765a2070482914de6c11ee3`; all fifteen inherited modules used by this runner were checked byte-for-byte against that commit. This deliverable is an **additive overlay**, not a stale whole-tree replacement. Raw SST tree text and pretrained teacher weights are not redistributed in this supplement. The seed-201 root-anchor and teacher-on-train-phrase logit caches are included as small safetensors files, pinned by hashes and source provenance.

Background: [SST train phrase annotations](https://aclanthology.org/D13-1170/); [soft-target distillation](https://arxiv.org/abs/1503.02531). These do not establish an independent SST generalization gain for this experiment.

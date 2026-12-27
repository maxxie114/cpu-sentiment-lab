# Supervised-contrastive root continuation: exploratory result

## Summary
Two new seed-201 Transformer continuations tested a supervised-contrastive representation penalty against previously completed self-anchor controls. This experiment was designed **after** prior reused-development results and is adaptive. It showed no accuracy gain on the original repeatedly used SST development set. That set is not fresh validation or test, and no original SST, IMDb or Yelp test answers were opened. The fixed seed-201 independent-evaluation candidate and published deployment recommendation remain unchanged.

The student has random-initialized Transformer lineage but inherits pretrained SST-2 DistilBERT supervision and uses a pretrained WordPiece vocabulary. Neither the base model nor these new models are pretraining-free.

| Seed | SupCon continuation | Reused two-pass control | SupCon − control, percentage points (paired normalized-sentence grouped bootstrap 95% interval) | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 401 | 729/872 (83.60%) | 731/872 (83.83%) | −0.23 [−0.57, 0.00] | 0 / 2 |
| 409 | 724/872 (83.03%) | 727/872 (83.37%) | −0.34 [−0.92, +0.23] | 2 / 5 |

The intervals are descriptive and conditional on the repeatedly used dev corpus and these two correlated seeds. Do not interpret them as fresh held-out evidence, a general proof that supervised contrastive training cannot help, or a new deployment recommendation. Freeze SHA256 `faf07fdeec1eab64d94bdd0b3d8c0dd015af5e2dff94bae91a89a56424166fe6`; the historical train-internal ranking nominated seed 401 before this dev scoring, but it does not replace the pre-existing fixed seed 201.

## Conditions and computation
Both new arms and existing controls start at the same frozen seed-201 weights and use the same historical 6,047 train roots, 63 updates, seed-specific batches, two dropout passes, one CPU thread, optimizer, and supervised + frozen-self-anchor loss. SupCon adds 0.1 times the supervised contrastive objective on the preclassifier normalized CLS/mean/max representation, temperature 0.3. Both gold classes are present in every train batch. The added similarity matrix and gradient mean **extra FLOPs**; the controls were not rerun and total computation is not exactly matched.

Recorded wall times including terminal internal scoring/bundle saving were 46.4 s and 47.85 s for supcon 401/409, versus 50.6 s and 45.85 s in the earlier controls. These separate runs do not isolate the timing overhead. Peak process RSS readings at completion were 2265.53/2303.11 MiB for supcon, versus 2290.50/2369.93 MiB for controls; process peak RSS is cumulative, not a per-arm allocation. All terminal optimizer-state model tensors matched the corresponding model bundle exactly after 63 updates.

## Post-hoc representation geometry
Calculated **after** reused-dev results on the historical, repeatedly used 864-root train-internal split (432 per class). Overall centered variance effective rank was 1.94 / 1.93 for supcon 401/409 versus 2.18 / 2.18 for matched controls. To avoid conflating between-class separation with within-class variation, pooled *class-centered* effective rank was also computed: **4.92 / 4.94** for supcon versus **5.63 / 5.64** for controls. Both describe more concentrated variance in these representations; neither proves information was lost or establishes a causal class-collapse mechanism. The full metric definitions and source are `supcon_geometry.py` and `supcon_within.py`; results are in `geometry.json` and `geometry_within.json`.

## Tests, source and prior work
Final offline suite: **79 passed**. It includes tests for contrastive numerical stability, permutation invariance, zero-weight two-pass update equivalence, output-overlap refusal, and geometry rank checks. The local study is based on the PR #15 source plus prior additive modules; the existing rdrop, self-anchor, teacher-root and base model modules were verified byte-identical to PR #17 merge `d643b40a72d4178d0cf3c4af6f867e93987b899a`. It is not a full PR #17 checkout. Deliver only the additive overlay files, not an older entire-tree replacement.

Methodological background: [Gunel et al., supervised contrastive fine-tuning](https://arxiv.org/abs/2011.01403); [Suresh and Ong, contrastive negative selection](https://aclanthology.org/2021.emnlp-main.359/). Neither paper validates this specific inherited-pretraining, small CPU student.

# Adaptive train-root teacher-target ablation

## Status and result
This follow-up was designed **after** viewing earlier results on the original, repeatedly reused SST development set. It is exploratory and adaptive, not a fresh held-out study. No original SST, IMDb, or Yelp test file or answer was opened. The previously fixed seed-201 candidate remains unchanged for its planned independent evaluation, and the published v0.5 deployment recommendation is unchanged.

We used the existing seed-201 Transformer as the common starting point. The two new treatment models use logits from the pinned pretrained SST-2 DistilBERT teacher on **6,047 historical training roots only**, mixed with gold supervised loss. The controls reuse the already completed frozen-student-anchor arms from the first consistency study, not reruns. Matching included initial weights, train root examples, seeds 401 and 409, two dropout passes, batches, update count, optimizer, loss coefficients, temperature and target margin cap. Candidate checkpoints were frozen based on repeatedly used train-internal performance before dev scoring; this selected teacher-root 409. Teacher target sign and confidence can both differ, so the treatment does not isolate either factor.

| Seed | Original-teacher root targets | Frozen-student targets | Teacher minus student, percentage points (paired grouped bootstrap 95% interval) |
|---|---:|---:|---:|
| 401 | 726/872 (83.26%) | 731/872 (83.83%) | −0.57 [−1.26, +0.11] |
| 409 | 726/872 (83.26%) | 727/872 (83.37%) | −0.11 [−0.92, +0.69] |

The intervals cross zero. This study shows no observed gain, not proof of equivalence or a general claim about distillation. Because many experiments have repeatedly used these same dev examples, neither a small gain nor a deficit is fresh independent evidence.

## Provenance and safeguarding
- Pretrained teacher revision: `714eb0fa89d2f80546fda750413ed43d93601a13`; its model weights SHA256 `7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa`. All teacher assets were checked against pinned project hashes. Student and teacher tokenizations matched exactly for all 6,047 roots.
- Cached logits SHA256 `fdcce576c6ae5bd587ffc44749375ae2c4a24029f34b4852744e7e0e3cfc3489`. Teacher fine-tuning on SST-2 is pretrained knowledge; the random-initialized student also inherits earlier pretrained-teacher supervision and a pretrained WordPiece vocabulary. This is not pretraining-free. Upstream teacher checkpoint selection or other upstream exposure to dev cannot be independently ruled out by this study.
- Frozen teacher-root study SHA256 `ad56ce5a29477d8df1f0487f6c56740bdd88b01fe62910584708b2db5629b073`; frozen prior-control study SHA256 `703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f`.
- Prior consistency source, model, optimizer snapshots and manifest are delivered separately and remain immutable: https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt . This supplement does not replace that release or PR #15 `8319200a640e86ea1cffd9a2104bbc04c539e96b`.
- Offline project tests before/after: **73 passed**. The tensor values in all eight terminal optimizer snapshots were independently checked against their corresponding model bundles, all exact matches after 63 updates. Individual model bundles, terminal optimizer/RNG states, lock/freeze records, metrics, prediction cache, source, and exact recovery commands are preserved.

## Independent-evaluation gap
A separate pool of rights-cleared, source-diverse movie sentences and independent human labels is still needed. No such labels were manufactured or opened here. Even zero errors on a finite holdout do not demonstrate population accuracy of exactly 100%: for illustration, 299 independent, representative trials with zero errors give an approximate one-sided 95% binomial lower bound of 99%; review/film clustering and label uncertainty require more careful design and may require more material. A small or easier benchmark is not a substitute for the original objective.

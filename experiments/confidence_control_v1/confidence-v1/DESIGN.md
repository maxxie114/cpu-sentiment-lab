# Root-confidence alignment: a controlled, post-parent follow-up

**Status of this source snapshot:** engineering and synthetic tests, not a fitted study or an accuracy result. The parent nine-arm study is running under its existing protocol. This code cannot fit a branch until the parent freeze, prediction receipt and independent metric audit exist. No frozen source from the parent is edited. A later, separately hashed `protocol.json` must bind the actual completed parents, targets, runtime and source before the first new update. The proposed contrasts and target rotation were chosen **before** any parent dev score was available; this is adaptive development research, not a blind preregistration.

## Question

Does confidence assigned to the correct sentence help a small sentiment model beyond the same distribution of teacher confidences assigned to different sentences? The [training-only audit](https://pub.hyperagent.com/api/published/pbf01MAV720KX_9JGD3GWKJ092HQGB/sst-transfer-gap-audit-v1.zip) found that the existing ±5 margin cap saturates 5,792 of 6,047 root targets. Removing the cap outright would change both the ranking information and the average strength of supervision. This experiment instead holds the mean fixed, then controls the whole target distribution.

## No new model selection

Use all three already named clean-replay trajectories (503, 509, 521), never the strongest arm after seeing scores. The starting states are their step-4,830 expansion endpoints. A is the already fitted step-5,082 gold-only replay result, used via the parent receipt without re-training or re-scoring it. B, C and D are **new** branches of four root passes, 252 updates per branch, and 2,268 updates total. None sees an edited input, a synthetic label, an internal validation target or a dev target in training. The three initializations are genuinely distinct but the four variants for a given seed share an expansion ancestor. The student began with random weights and inherited pretrained SST-2 DistilBERT supervision and WordPiece; its teacher is not an inference component. The code keeps seed201 and v0.5 unchanged.

| Name | Input for each root | Loss |
|---|---|---|
| A · replay | Real gold label | Existing smoothed CE endpoint |
| B · capped | Real gold + clipped teacher probability | Mixed CE/KL |
| C · aligned | Real gold + varying confidence assigned to its own sentence | Mixed CE/KL |
| D · rotated | Real gold + the same set of confidences rotated among matching roots | Mixed CE/KL |

Positive target probability uses temperature 2.5. B uses `sigmoid(clip(m,−5,5)/2.5)`, where `m` is the teacher positive logit minus the negative logit. For C, scale the absolute margin monotonically within strata of gold class, teacher sign and length (up to 16, 17–32, 33–64 WordPieces). Bisection matches each stratum's mean winning-class probability to B. For D, permute the aligned values within each group by a seeded cycle (PCG64 seed 2026122701). All three seeds share one fixed rotation, not three independent randomization tests. A matched group can still differ in topic and difficulty. The groups use only genuine training labels. Hashes of the three probability arrays and the permutation must match the previously delivered `contrast.json`.

For B/C/D compute `0.58 × CE + 0.42 × 2.5² × KL(q || softmax(student / 2.5))`, smoothing 0.035. The binary probability vector is `[1−q, q]`; do not soften or cap q twice. Unlike a second softmax of reconstructed logits, this uses the already pinned float32 probability. Agreement with the prior capped formula is tested within rounding tolerance, not bitwise. Root optimization uses the previous RNG schedule, batch plans, learning rates, fresh fused AdamW, weight decay and gradient clipping. No feature or lexical loss is active in these four root passes. The disposable feature head is retained unchanged in private recovery states but not used for prediction.

## Integrity and resource controls

Only use [PR27](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7) and the verified parent and audit packages described below. Verify the parent protocol, teacher cache, all nine frozen records and endpoint bytes, initialization and per-seed trace prefixes, and the parent analysis and audit pins. For every variant, use the parent's actual random stream and its original **global** step in the trace. Compare digests at local root steps 63, 126, 189 and 252. Check initial tensors, terminal RNG, endpoint and state history before accepting a branch. Treat missing, altered or over-budget records as a stopped study, not grounds for replacement. Use one writer, two CPU threads, and 240 arm-specific charged seconds per new branch. The budget includes parent-state initialization, resume and the new update/checkpoint/export sections measured by the per-branch ledger; prerequisite scans and post-fit verification are separate overhead. Preserve all pre-existing states and all 36 new checkpoints privately. Interrupted receipts are charged against the budget. No purchase or remote training is involved.

## Analysis after the second freeze

- **Primary: C minus D** in accuracy on the original, repeatedly reused 872-row binary SST dev set. This tests row-specific assignment of confidence conditional on the chosen training strata.
- **Secondary: C minus B** tests practical benefit over the cap. **B minus A** tests the net effect of retaining the teacher term and changing the CE mixture. It does not isolate only teacher quality.
- Use one final endpoint per arm. Pair identical rows by seed, report counts, newly correct and newly wrong rows, cross-entropy and its change, mean accuracy difference and sample standard deviation across seeds. Use 20,000 shared normalized-sentence group bootstrap draws, NumPy RNG seed 20261228. The independent arithmetic check requires 872 unique groups and verifies the results via a second implementation using stored logits. Descriptive intervals condition on chosen models, one fixed rotation and an adaptively reused split. No family-wise confirmatory claim, independent test claim or release decision follows.
- Use one dedicated evidence directory. If interrupted, preserve it and reconcile existing evidence before authorizing a recovery. The empty-directory guard is not a global registry. No new branch inference until all nine new endpoints are frozen and verified together. No original test file is required. No public weights.

## Dependencies and tests

This is an additive companion, not a module to insert into the pinned `cpu_sentiment` source. Put the five files in `confidence-v1/` together. Set `PYTHONPATH` to the absolute paths of the unmodified PR27 `src/` and the following three source directories. Keep the exact CPU dependencies described in the parent protocol. Imports use plain modules; use `python -m pytest -q -p no:cacheprovider confidence-v1` explicitly rather than relying on the root test discovery configuration.

| Dependency | Extracted directory | Verified archive SHA-256 |
|---|---|---|
| [Fresh pre-fit source](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) | `study/` | `d749bf33f32dbbeb61be87774f811953ef8a0c7f5ab28b0607df10ee4c8d8b75` |
| [Evaluator and audit](https://pub.hyperagent.com/api/published/pbf01MAV4J5PG_QEEJF442CDB3ZBH6/sst-fresh-evaluator-source-tests-v1.zip) | `analysis-v1/` | `0133e8b21ad45697fb6c5f82bcedc1d13abbd523df1c49a2187d552cec8855ff` |
| [Transfer diagnostics](https://pub.hyperagent.com/api/published/pbf01MAV720KX_9JGD3GWKJ092HQGB/sst-transfer-gap-audit-v1.zip) | Archive root | `7f08150fb5030f04b73d5609ea744e0b5d95321b12a341db85b7abf73a032c81` |

Tests use mock targets and tiny synthetic students, including the 6,047-row mapping with synthetic logits, toy nine-branch flow, interruption recovery and equality of original and branch RNG histories. They do not test the as-yet-unavailable real parent freeze. A first rehearsal exposed a hardcoded 252-step check against the four-step toy schedule; it now uses the declared layout total, which is still 252 in production.

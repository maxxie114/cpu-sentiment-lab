# When does lexical knowledge reach the student?

**The input embeddings align most closely with the teacher on the IDs that never occur in a training sentence.** On the IDs actually read, the alignment is weak early and changes little in the four final gold-only passes. This motivates testing an earlier lexical learning stage. It does not imply that cosine is an accuracy metric, or that increasing it will improve sentiment classification.

This retrospective uses only saved training artifacts, not a new model pass. It measures three matched clean-replay and three type-context training trajectories from the [nine-arm study](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) and [type-context study](https://pub.hyperagent.com/api/published/pbf01MAVQRSV5_VQV3G1YDPT6VG95J/sst-type-context-results-v1.zip). The earlier reused-development outcomes were already known. No development, internal or original test row enters this analysis. Neither an accuracy result nor a model release.

## What changed during learning

For each non-special vocabulary ID, take the cosine of the student's **input embedding** and its own 256-dimensional target. The target is a centered principal-component projection of a pretrained, SST-2-fine-tuned DistilBERT word embedding ([pinned projection code](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/src/cpu_sentiment/repr_data.py#L155-L159)). The students started randomly. Each expansion update trained the lexical loss on observed IDs and 256 uniformly sampled IDs. An ID absent from all clean text can still get lexical updates. Unlike observed IDs, it receives no contextual sentence gradient through an input occurrence. Both arms use only clean text, with identical replay, RNG and learning rates within each pair.

| Update | Replay cosine, token-weighted | Type-context, token-weighted | Replay absent-ID cosine, type mean |
|---|---:|---:|---:|
| 230 | 0.043 | 0.038 | 0.076 |
| 690 (one pass) | 0.164 | 0.157 | 0.539 |
| 1,380 | 0.291 | 0.290 | 0.890 |
| 2,760 | 0.346 | 0.347 | 0.981 |
| 4,830 (expansion ends) | 0.372 | 0.372 | 0.996 |
| 5,082 (root phase ends) | 0.372 | 0.371 | 0.996 |

Occurrence weights count each content position in the 66,215 clean training rows once, not all its repeated presentations. Means average the three seeds equally. The root-only change in the replay mean was −0.00058. A small change in an average cannot rule out offsetting movements or changes elsewhere in the network.

| Clean occurrences per ID | IDs | Content positions | Final replay cosine | Rotated target | Mean student norm |
|---|---:|---:|---:|---:|---:|
| None | 18,873 | 0 | 0.996 | 0.142 | 0.494 |
| 1–3 | 1,310 | 2,935 | 0.677 | 0.031 | 0.876 |
| 4–100 | 9,320 | 204,133 | 0.455 | 0.033 | 0.978 |
| 101+ | 915 | 538,852 | 0.410 | 0.134 | 1.107 |

The last table weights IDs equally within bands. The rotation compares each student with the previous target in ascending ID order within its band, wrapping at the end. It is a deliberately mismatched reference, not a randomized null. Cosines depend on the chosen coordinates; useful task-specific departures can lower them. The frequency bands, time points and follow-up are exploratory, chosen after a preliminary screen. IDs 104–30,521 are eligible for uniform sampling; some are unused vocabulary slots. No inference about the subset relevant to unseen reviews follows from the absent band as a whole.

## Is there polarity information in the target geometry?

Among **1,804 distinct** WordPiece IDs with a labeled training example consisting of only that ID between the two boundaries, the closest **other** ID in the projected teacher space shared the training label **1,531 times (84.87%)**. Expected agreement for an ID chosen uniformly from all others is **52.61%**, accounting for class counts. Negative anchors linked to 555 negative and 140 positive neighbors; positive anchors linked to 133 negative and 976 positive neighbors. Each directed edge uses cosine, excludes self and breaks ties by lower ID. Duplicate IDs are collapsed; contradictory labels would fail the audit.

**This is a relation between training labels, not held-out accuracy.** The teacher was already fine-tuned on SST-2. Label exposure upstream, repeated fragments, related words, reverse edges and shared neighbors all matter. One-piece phrases are not full sentences. The result provides a reason to test lexical learning, not evidence of independent generalization.

## Optimization checks

| Norm before clipping above 1 | Matched replay | Type-context |
|---|---:|---:|
| First expanded pass | 2,029/2,070 | 2,031/2,070 |
| Last expanded pass | 330/2,070 | 363/2,070 |
| All expanded passes | 9,227/14,490 | 9,617/14,490 |
| Gold-only root phase | 5/756 | 8/756 |

This is the global norm of the combined gradient **before** clipping at 1.0 ([parent engine](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), `Engine.update`). The scale factor in the JSON is reconstructed, not an effective AdamW learning rate. The loss, decay schedule, example set and optimizer change by phase. The telemetry cannot assign clipping to any one loss or justify removing clipping. In particular, the root phase alone is not an obvious target for a clipping intervention.

**Next test:** fit the existing lexical loss briefly on random token embeddings before the first joint task update. Compare fixed matched fresh starts against the original replay controls. Hold downstream training and the endpoint rule fixed. The intervention would add prior lexical supervision and compute; it would not identify the isolated effect of timing. Keep the test splits sealed and all earlier recommendations unchanged.

## Evidence and verification

[Aggregate history](diagnostic.json) · [Independent arithmetic](independent.json) · [Extractor](lexical_audit.py) · [Second implementation](check_independent.py) · [Tests](test_lexical.py)

The extractor links 129 record headers to two original freeze digests, verifies their trace and diagnostic prefixes, and hashes the 36 state payloads it reads before restricted tensor loading. It reconciles 30,492 training diagnostics. A second implementation used the frozen inference-format token tables, NumPy float64, a separate position counter and a Euclidean search on unit directions. It reproduced all four neighbor counts; maximum absolute error over 90 terminal reductions was below 1.75e−8. Neither implementation invokes the model. An initial run stopped on an unavailable Python 3.11 checksum helper before loading the arrays; the delivered code uses streaming SHA-256 on Python 3.9.

```sh
sha256sum -c SHA256SUMS
python verify_lexical.py
python -B -m pytest -q -p no:cacheprovider test_lexical.py
```

The checker needs only the standard library. Add `--replay-freeze PATH --context-freeze PATH` using `evidence/freeze.json` and `evidence/context/freeze.json` respectively from the linked downloads to verify external history bindings. Tests require NumPy, PyTorch and pytest. To regenerate privately, run `lexical_audit.py --cache CACHE --replay PARENT --context TREATMENT --out NEW_JSON` with the original pinned training records and two CPU threads; use the same flags plus `--report NEW_JSON` and a distinct new output for `check_independent.py` (also requires safetensors). Public checks cannot reconstruct the private arrays or prove their provenance. No text, token lists, labels, model tensors, per-example predictions or private storage locations are distributed. Suggested integration: `experiments/lexical_transfer_v1/diagnostic/`.

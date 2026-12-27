# WordPiece spelling features: useful against a sham, almost even with ordinary counts

**Stop this feature proposal.** Genuine spelling features gave 42 more correct training-root decisions than a matched rotation, but only **2 more out of 6,047** than the archived count-only model. The [fixed decision rule](DESIGN.md) required at least 31 more than each comparator. Comparing only with the weaker rotated control would overstate the case for a Transformer trial.

This is a new **sparse ridge screen on original training folds**, not a Transformer, a release candidate or independent validation. No previous model was rerun. No teacher outputs, pretrained neural weights, original development or test data entered the fits. The existing pretrained WordPiece vocabulary supplies both token IDs and their spellings.

## Results

| Representation | Correct / 6,047 | Agreement | Signed-score MSE |
|---|---:|---:|---:|
| WordPiece identity and actual character trigrams | 4,548 | 75.21% | 0.72876 |
| WordPiece identity and rotated character trigrams | 4,506 | 74.52% | 0.74879 |
| Archived WordPiece counts only, same exclusions | 4,546 | 75.18% | 0.73747 |

**Primary:** real minus rotated +0.695 percentage points: 328 correct only under the actual spelling map, 286 only under the rotated map. **Secondary:** real minus ordinary identity counts +0.033 pp. That is a net difference in totals, not necessarily two individual switches. Only the previous count aggregate is available here; no claim about its paired switches is made.

| Fold | Query roots | Excluded phrases | Fit rows | Counts | Rotated | Real | Real − rotated |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 8,172 | 56,863 | 869 | 860 | 873 | +13 |
| 1 | 1,244 | 8,248 | 56,718 | 950 | 948 | 941 | −7 |
| 2 | 1,205 | 7,780 | 57,225 | 909 | 894 | 906 | +12 |
| 3 | 1,209 | 8,037 | 56,964 | 892 | 888 | 903 | +15 |
| 4 | 1,214 | 8,133 | 56,863 | 926 | 916 | 925 | +9 |

Four of five folds favored real over rotated, but only two favored real over counts. MSE was lower than both comparators. Three of the four required conditions passed; the comparison with ordinary counts failed. No neural trial, alternative gram widths, coefficient search or seed tuning follows from this result. This is a resource decision, not a proof that character information is useless.

### Missing-identity check

On the 1,789 roots containing at least one eligible ID absent from that fold’s fit set, real versus rotated gave **1,321 vs 1,306**, +0.84 pp (103 gains, 88 losses). On the other 4,258 it gave **3,227 vs 3,200**, +0.63 pp (225 gains, 198 losses). These are descriptive slices. They do not establish that spelling resolves unfamiliar words, and there is no archived count-only result for either slice.

## What was controlled

1. Reconstruct the exact five **`purged`** training memberships from [PR53](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) and its [verified archive](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip). Omit each complete query root and remove every distinct non-root input of at least four content WordPieces found contiguously inside a query root. This includes the six unmatched fold–phrase incidences retained in the earlier matched comparison. Removal depends on input content, not query sentiment. Two independent membership algorithms and all five fit-index digests agreed. The rule is not full review or source-tree separation; shorter overlaps and related text can remain.
2. Retain unmodified token identities for ineligible entries. On each eligible ID split unit squared norm equally between its unique identity and the normalized bag of distinct boundary-marked character trigrams. The vocabulary provides **25,652** eligible entries and **6,005** distinct trigrams. For the sham, rotate only the spelling component within 38 exact groups defined by initial/continuation role, letter length and number of distinct trigrams. Five singleton groups cannot move. This preserves sparsity and norms, but not frequency-weighted co-occurrence or the resulting training penalty. The segmentation vocabulary is fixed, not built from the withheld folds.
3. Use PR53’s training-centered ridge rule with the same intercept, length scaling, regularization rule and strict sign prediction in every new fit. The fully purged count reference (4,546) comes from [the saved PR53 result](prior.json), not the 4,506 root-only reference in an earlier readout. The new rotated condition also happened to produce 4,506; they are different experiments.

All ten new fits were checked by centered LSQR and a separate conjugate-gradient system with an unpenalized intercept. Every classification agreed and the maximum signed-score discrepancy was below 3.93 × 10⁻¹¹. The run took 13.45 wall seconds and 22.69 CPU seconds, peak RSS 324.08 MiB. Fold training data overlap and earlier results informed the question. These are exploratory comparisons only; no benchmark adjustment, promotion, or causal claim.

## Verification

[Aggregate evidence](aggregate.json) · [Protocol](DESIGN.md) · [Feature maps](sharing.py) · [Training code](screen.py) · [Test record](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_screen.py
python -B -m unittest -q test_sharing test_screen_public
# Optional external check using the previously extracted PR53 directory
python -B verify_screen.py --prior /path/to/training_span_audit_v1
```

These 18 tests and the verifier use only the standard library. With NumPy 2.0.2, SciPy 1.13.1 and the exact PR53 directory on `PYTHONPATH`, run `python -B -m unittest -v test_sharing test_sparse test_screen_public` for **24 tests total**. Public verification checks the method, prior and result digests, arithmetic, fit membership commitments, solver records and decision. The authorized training cache and exact vocabulary are needed to reproduce fitting via `screen.py --cache CACHE --vocab VOCAB --out NEW_JSON`. No pretrained weights, private paths, vocabulary content, raw examples, token lists, predictions or fitted coefficients are included. Suggested additive destination: `experiments/training_spelling_screen_v1/`.

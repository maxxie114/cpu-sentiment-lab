# Cross-fitted lexical supervision improved a standalone student on the pilot fold

**The student reached 80.34% agreement, up 1.87 percentage points over ordinary training and 1.53 points over the rotated-target control. Both starts improved, and all three prespecified criteria passed.** This supports replication on the other folds. It does not qualify the model for release.

The scored model was one randomly initialized Transformer with 1,062,786 parameters. It used no extra inputs, lexical classifier, ensemble, teacher or reranker at prediction time. During training only, new linear models provided soft targets. The system inherits pretrained WordPiece segmentation but no pretrained neural weights or neural teacher outputs. The [earlier lexical classifiers and probability averages](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) were diagnostic, not substitute student results.

**Scope:** one previously inspected training fold, 1,175 distinct omitted training roots, two fixed starts. The 2,350 pooled decisions per policy are not 2,350 independent examples. Neither the absolute number nor the change is a new SST development or test result. No comparisons with the high-80s or 90% targets are warranted across different splits. No change to the fixed seed201 independent nominee, v0.5 deployment recommendation, or ≥90% independent release requirement.

## Results

| Standalone student training | Seed 601 correct | Seed 607 correct | Total / 2,350 | Agreement | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical targets | 939 | 949 | 1,888 | 80.340% | 0.43361 |
| Rotated lexical targets | 915 | 937 | 1,852 | 78.809% | 0.47187 |
| Ordinary training, cached | 911 | 933 | 1,844 | 78.468% | 0.58080 |

| Left minus right | Correct only on left / right | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 125 / 89 | +1.532 pp | [+0.170, +2.851] | −0.03826 |
| Aligned − ordinary | 116 / 72 | +1.872 pp | [+0.681, +3.064] | −0.14719 |
| Rotated − ordinary | 84 / 76 | +0.340 pp | [−0.766, +1.447] | −0.10893 |

The aligned condition gained 24 and 12 correct decisions against rotation, and 28 and 16 against ordinary training. The [pre-fit rule](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9) required a strict gain over both alternatives on both starts, at least 24 net correct out of 2,350 over each in aggregate, and no worse pooled log loss. The observed net gains were 36 and 44. The rotated comparison also reduced loss relative to ordinary training; the full reduction cannot be attributed to sentence-specific alignment alone.

The intervals are percentile descriptions from 20,000 paired draws of roots with replacement, retaining both starts and all policies together (NumPy default RNG 20270109). Independent numerical convolution of the joint changes gave the same endpoints except for the primary upper limit, one net decision higher (+2.894 rather than +2.851 pp). The prespecified seeded interval is reported. These intervals condition on these particular fits and roots: they do not incorporate variation across folds, training runs, related reviews or prior adaptive research. Both gains describe a pilot, not a population guarantee.

## How the training signal was isolated

1. **Outer exclusion.** Use the original [PR54 student roster](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) for fold 0. It was the sole matched-block roster identical to the [PR53 complete containment purge](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be). The 56,863 fit examples exclude all 1,175 query roots and all qualifying contained non-roots. Example order, lengths and labels are fixed. Query content had been used only to form the outer exclusion. No query labels or prior outer model scores were used as training targets.
2. **Nested supervision.** Reusing lexical margins from previous outer folds could import information from the current evaluation fold. Instead, group the actual fit rows by transitive links: one complete input with at least four content WordPieces occurring within another, or identical sorted content multisets. Independent trie/slice and graph/union-find implementations agreed. The 146,750 directed containment links and 26 bag links yielded 18,611 components, largest 182 rows. These are exact token rules, not proof of common ancestry. Shorter spans, paraphrases and shared reviews can remain.
3. **Fresh fits.** Assign whole components to five balanced inner folds. For each, fit the fixed log-count-ratio logistic learner on the other four with a new fit-only unigram and ordered-bigram vocabulary. Each soft target therefore comes from a learner that saw neither that row nor another member of its identified component. No teacher was trained on the outer query roots. Each of the 56,863 fit rows got exactly one probability. Two solvers agreed on all hard signs, maximum absolute margin difference below 1.61 × 10⁻⁶. In a synthetic regression test, flipping a held inner fold’s labels left that fold’s aligned scores bitwise unchanged.
4. **Matched assignment.** The positive target was `0.65 × (0.965 y + 0.0175) + 0.35 × p`, for binary training label `y` and inner lexical probability `p`. The control rotated `p` within the same inner fold, root/phrase role, exact length and training label. It preserved each stratum's probability multiset and the exclusion of the receiving row. Across 1,066 strata, 56,758 slots changed probability by more than 10⁻⁵; mean absolute change was 0.24055. 97 singleton strata were immovable. Alignment changes which example receives which confidence, not the overall soft-target distribution in a stratum. Batch effects and correlated text remain possible.
5. **Single-model scoring.** All four fresh students started from the original two pristine random draws. Initial identities, four training passes, minibatches and the midpoint and terminal mask, label, learning-rate and dropout traces matched the [archived unweighted controls](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0). Target commitments were checked separately. No family weighting, spelling feature, teacher embedding or lexical side-channel was used. All four endpoints were jointly frozen before scoring, and the two old controls were read from their original receipts, never rerun.

## Execution, recovery and review

The five lexical fits took 23.14 summed wall seconds. All four student arms finished in the original single-worker run (4,752 updates). Twelve reservations closed, charging 203.493 seconds, with 202.190 summed training-segment wall seconds / 398.285 CPU seconds and 606.71 MiB peak RSS. Shared setup, checks, evaluation and backups are separate. Midpoints are trace records only. The four terminal full model/optimizer/RNG states total 51,711,840 bytes; each was independently downloaded, verified and retained privately. A separate private index was compared to all 92 original members. The scoring audit checked 4,700 new and 2,350 cached decisions, all three paired contrasts and seeded intervals. Maximum log-loss discrepancy <1.12 × 10⁻¹⁶. The original development, historical internal and SST, IMDb and Yelp test splits stayed closed.

[Protocol](protocol.json) · [Inner-fold records](evidence/targets.json) · [Training histories](evidence/execution.json) · [Joint freeze](evidence/freeze.json) · [Report](evidence/report.json) · [Decision audit](evidence/audit.json) · [Test log](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_nested_results.py
python -B -m unittest -v test_nested_results
# Optional independent parent files, with paths to the earlier extractions:
python -B verify_nested_results.py --protocol /path/to/PR64/protocol.json \
  --previous /path/to/PR55/evidence --sparse /path/to/PR53/aggregate.json \
  --family /path/to/PR58/protocol.json --lexical /path/to/PR63/prefit
```

The checker and 30 tests use only the standard library. They check the committed record chain, arithmetic, control bindings, resource ledger, independent distribution calculations and stop rule. They do not reconstruct private examples, teacher probabilities, neural tensors or the original row-ordered random draws. The [PR64 source archive](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) contains the full training and audit code. The local protocol and lock checker are exact PR64 copies; the parent report is the exact PR55 file. The results verifier adapts PR59’s outcome accounting. No new model payloads, raw data, per-example predictions, probabilities or private references are included. Suggested destination: `experiments/nested_lexical_student_v1/results/`.

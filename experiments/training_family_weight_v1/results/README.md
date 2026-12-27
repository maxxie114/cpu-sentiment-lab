# Weighting nested training phrases did not improve accuracy over both controls

**Stop this weighting rule.** The family-based weights made total phrase weight more even across training sentences and lowered pooled log loss, but produced **11 fewer correct decisions** than rotating the same weights and only **two more** than leaving all weights equal. Neither accuracy criterion in the [pre-fit plan](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3e6021c66f8cfbc42974dc6b6cce2710fae225c0) passed. Do not tune the exponent, swap the sham, change the cutoff or promote a model on these results.

**Scope:** one previously inspected training fold, 1,175 distinct omitted training sentences, two fixed starts. Each policy therefore has 2,350 decisions, not 2,350 independent examples. These are internal measurements, not official SST development or test accuracy, and not independent release evidence.

## Results

| Loss weighting | Seed 601 correct | Seed 607 correct | Pooled correct / 2,350 | Agreement | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Intact family weights | 909 | 937 | 1,846 | 78.553% | 0.57166 |
| Same weights rotated within strata | 915 | 942 | 1,857 | 79.021% | 0.57685 |
| Uniform, cached from earlier fits | 911 | 933 | 1,844 | 78.468% | 0.58080 |

| Contrast (left − right) | Correct only on left / right | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Family − rotated (primary)** | 69 / 80 | −0.468 pp | [−1.447, +0.511] | −0.00520 |
| Family − uniform | 74 / 72 | +0.085 pp | [−0.979, +1.149] | −0.00915 |
| Rotated − uniform | 69 / 56 | +0.553 pp | [−0.340, +1.447] | −0.00395 |

Family weighting lost to rotation on both starts (−6 and −5). Relative to the earlier uniform endpoints it lost two decisions on seed 601 and gained four on 607. The rotated control is not a retrospectively selected candidate. The prespecified rule required intact weights to beat both comparators at both starts, add at least 12 correct decisions relative to **each** in aggregate, and have no worse mean log loss than either. Only the loss requirement passed. These results do not establish that all forms of reweighting are ineffective.

The conditional intervals use 20,000 paired resamples of the same 1,175 roots, carrying both seeds and all three methods together. A separate numerical convolution of the anonymous signed-change patterns yielded the same two endpoint quantiles for all three contrasts. This is an arithmetic check, not independent replication. The intervals do not account for training randomness, possible related reviews, adaptive research decisions or choice of a single fold.

## Why this comparison was useful

The [previous polarity audit](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aee1c99b8c574183f86799b1c51709fd3d0d8004) found that retaining phrases from inside **omitted sentences** can shift predictions toward those phrases' labels. This is a different question: once such exposure is blocked, does it help to downweight dense groups of phrases **within the remaining training set**?

- Fold 0 was the only [PR54 matched-block fold](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) with exactly the [PR53 fully purged training membership](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be). No qualifying contained phrase remained from the omitted roots. This does not exclude shorter overlaps, related reviews or alternative segmentation, and it is not proof of tree-disjointness. The earlier outcomes were already known. Limited storage constrained this to a one-fold pilot.
- All three methods used 56,863 fit examples, including 4,872 complete training roots. A non-root sequence of at least four content WordPieces counted as eligible if it occurred in exactly one fit root. This is a containment proxy; ancestry is not assumed. The active treatment assigned eligible phrases inverse-square-root weights by the number of eligible phrases in their family and normalized them to mean one within training label × exact length. Only fit examples and their own labels entered weighting. The sham rotated those weights deterministically within each stratum. The complete weight distribution per stratum stayed fixed; the mapping to rows changed. Root weights and all ineligible examples stayed at one.
- There were 31,577 eligible phrases and 4,626 nonempty families across 110 strata. Between intact and rotated assignments 29,292 weights differed. The coefficient of variation of total **eligible phrase weight per family** fell from 0.612 under uniform weighting to 0.351 under intact weighting, versus 0.628 under rotation. This confirms the intended redistribution, not similar gradient magnitudes or better generalization. Batch weight sums can differ. Weighting was applied before averaging over the number of batch examples, not divided by the weight sum.
- Four new random-initialization Transformers used the original fixed two starts, two blocks, 64-wide hidden representations and 1,062,786 parameters. They inherited the pretrained WordPiece vocabulary only, **no pretrained weights or teacher targets**. Masks, labels, learning rates, epoch ordering and dropout randomness matched the [two previous uniform fits](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0). The uniform endpoints used the framework's mean reduction; minor numerical differences from averaging a vector of weighted losses cannot be ruled out. They were not retrained or run again.

## Execution and recovery

All four fits completed in the original single-writer CPU run with no restart, 4,752 optimizer updates, 12 closed reservations, eight recovery states (103,164,864 bytes) and eight matched historical trace prefixes. Charged time totaled 199.227 seconds, summed update segments 198.922 wall seconds / 393.740 CPU seconds, and peak RSS 604.88 MiB. Charges are per-arm training measurements; preparation, verification, scoring and archival are separate. The complete histories passed checks before all four models were frozen together. A single query pass produced 4,700 new decisions. The audit used another 2,350 existing predictions, checking all 7,050 integer decisions, losses, paired changes and 20,000 seeded draws. The maximum absolute difference between the two float64 mean log-loss reconstructions was below 1.12 × 10⁻¹⁶. Two private recovery parts were downloaded again and matched all 47 originals per seed. No weights or individual predictions are included here.

The original development and historical internal splits and the SST, IMDb and Yelp tests stayed closed. No release; independent nominee seed201 and v0.5 deployment recommendation are unchanged.

## Verification

[Protocol](protocol.json) · [Training log](evidence/training.log) · [Execution](evidence/execution.json) · [Joint freeze](evidence/freeze.json) · [Report](evidence/report.json) · [Audit](evidence/audit.json) · [Tests](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_family_results.py
python -B -m unittest -v test_family_results
# Optional external comparisons against the original earlier packages
python -B verify_family_results.py --protocol /path/to/PR58/protocol.json \
  --previous /path/to/PR55/evidence --sparse /path/to/PR53/aggregate.json
```

The standard-library verifier checks historical links, hashes, record chains, time debits, endpoint arithmetic, paired changes, stop criteria and conditional distributions. The 19 tests include corruption checks. Public checks cannot reconstruct private weights or the row-ordered random draws. The [PR58 pre-fit ZIP](https://pub.hyperagent.com/api/published/pbf01MAW04538_ZEN43PSBQ2QYFEEG/sst-family-weight-prefit-v1.zip) contains the fit, scoring, audit and recovery source. `verify_family_lock.py` and `protocol.json` are verbatim copies for verification. `evidence/previous-report.json` is the exact PR55 record. Suggested additive path: `experiments/training_family_weight_v1/results/`.

# The students moved toward both lexical classifiers

**The replicated accuracy gain came with closer agreement to two simple lexical rules. The cached evidence does not establish that the ratio weighting itself was essential.** Compared with rotated supervision, the aligned Transformer changed 713 decisions. It moved toward the ratio classifier on 445 and away on 268. But 161 of the 177 net moves toward that classifier occurred where the plain classifier made the same prediction. On the 425 sentences where the two rules disagreed, the preference for the ratio rule reversed between starts.

This is a post hoc diagnostic of **frozen** decisions on omitted training sentences. There were no new fits or forward passes. No one combined predictions. No prediction here qualifies as independent release evidence.

## What is being compared

The [student replication](https://pub.hyperagent.com/api/published/pbf01MAW49NN5_80P51TQJNQ5WEBA7/sst-nested-replication-results-v1.zip) trained a small randomly initialized Transformer with WordPiece segmentation. The **aligned** condition mixed 65% smoothed training label with 35% lexical probability from a classifier that excluded the receiving row’s overlap group. **Rotated** reassigned these probabilities within matched groups, and **ordinary** trained only on smoothed labels. Neither training intervention adds a classifier at inference. The earlier [PR63 classifiers](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) both use binary unigrams and ordered bigrams. One scales features by class log-count ratios; the other does not.

These two **proxies** were fitted on each entire purged outer training roster. They were **not** the 20 inner classifiers that generated student targets. They are useful because the exact query order and outer fit membership match the students, not because they are independent or ground truth. We compared only folds 1–4. The pilot contributes no predictions. Each of the 4,872 training sentences contributes one decision per start to each policy. All reports below preserve their pairing.

| Student | Correct / 9,744 | Accuracy | Gold log loss | Ratio agreement | Plain agreement |
|---|---:|---:|---:|---:|---:|
| Aligned | 8,054 | 82.656% | 0.39484 | 88.116% | 87.603% |
| Rotated | 7,915 | 81.229% | 0.43719 | 86.299% | 86.115% |
| Ordinary | 7,953 | 81.619% | 0.49173 | 86.197% | 85.971% |

**Agreement is not accuracy.** An aligned decision that follows a wrong lexical prediction increases agreement while decreasing accuracy. The first three numeric columns reproduce the earlier results; the last two measure correspondence, not a new 88% student result.

## Changes measured without reference labels

Each row compares aligned supervision with the indicated control. A move toward means that the control disagreed with the proxy and aligned agreed. A move away is the reverse. With binary outcomes each changed decision must do exactly one of these. Intervals have percentage-point units, computed over 9,744 paired decisions with starts kept together by root.

| Control | Proxy | Toward | Away | Net | Δ agreement (pp) | Paired 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Rotated | Ratio | 445 | 268 | +177 | +1.817 | [+1.232, +2.401] |
| Rotated | Plain | 429 | 284 | +145 | +1.488 | [+0.903, +2.073] |
| Ordinary | Ratio | 427 | 240 | +187 | +1.919 | [+1.365, +2.473] |
| Ordinary | Plain | 413 | 254 | +159 | +1.632 | [+1.078, +2.186] |

### Where the rules disagree

The two classifiers agreed on 4,447 sentences and disagreed on 425 (8.72%). Only that latter subset can distinguish the two directions. Of its 850 paired decisions, 162 switched versus rotation (89 toward ratio, 73 toward plain), and 150 switched versus ordinary training. For example, the net ratio agreement gain versus rotation was **161 on shared predictions plus 16 on disputed predictions**. The corresponding plain gain was 161 minus 16.

| Control | Toward ratio | Toward plain | Net toward ratio, 601 / 607 | Ratio gain minus plain gain (pp) | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Rotated | 89 | 73 | -9 / +25 | +0.328 | [-0.226, +0.903] |
| Ordinary | 82 | 68 | -14 / +28 | +0.287 | [-0.226, +0.800] |

The difference of gains counts each disputed switch twice because moving toward one rule is moving away from the other. For the first row it is `100 × 2 × (89 − 73) / 9,744`. Both intervals span zero. This is **not** evidence that the two training procedures would be equivalent: a plain-target student was not trained in either parent study.

### Every fold and both starts

Each pair is the net number of additional agreements for starts 601 / 607. All 32 entries are positive. The much smaller distinction between the two lexical rules is not uniformly positive.

| Fold | Roots | Proxy disagreements | Ratio vs rotated | Plain vs rotated | Ratio vs ordinary | Plain vs ordinary |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 107 | +12 / +32 | +10 / +14 | +18 / +29 | +14 / +11 |
| 2 | 1,205 | 116 | +15 / +31 | +17 / +25 | +10 / +32 | +22 / +28 |
| 3 | 1,209 | 111 | +19 / +29 | +23 / +7 | +22 / +23 | +24 / +5 |
| 4 | 1,214 | 91 | +8 / +31 | +22 / +27 | +19 / +34 | +37 / +18 |

The last three columns below count **sentences**, not decisions. They exclude roots changing on only one start and roots unchanged on both.

| Control | Proxy | Net by start 601 / 607 | Both toward | Both away | Opposite changes |
|---|---|---:|---:|---:|---:|
| Rotated | Ratio | +54 / +123 | 63 | 30 | 22 |
| Rotated | Plain | +72 / +73 | 56 | 37 | 22 |
| Ordinary | Ratio | +69 / +118 | 50 | 24 | 24 |
| Ordinary | Plain | +97 / +62 | 46 | 28 | 24 |

### Confidence changed as well as hard decisions

| Student | Mean absolute margin | Cosine with ratio | Cosine with plain |
|---|---:|---:|---:|
| Aligned | 2.1969 | 0.90517 | 0.88502 |
| Rotated | 1.9006 | 0.83595 | 0.81349 |
| Ordinary | 3.0381 | 0.84304 | 0.81935 |

Margins are the positive minus negative logits. Cosine is computed on each fold and start separately, without subtracting the mean, then weighted by query counts. Both cosines were higher for aligned than either control in all eight comparisons. A uniform positive scaling of a student's margins cannot change either its cosine or its hard decisions. The observed changes therefore go beyond a single global change in confidence. Cosine is not a direct measurement of the training mechanism. Using the second archived solver changed any cosine by less than 1.24 × 10⁻⁹.

## Where the accuracy gains and losses occurred

Only now do we partition by the proxy’s correctness. Positive net counts mean more correct student decisions. Negative log-loss changes favor aligned. The two proxy partitions each cover the entire population; **do not add them together**.

| Control | Proxy status | Decisions | Repairs | Regressions | Net correct | Δ log loss |
|---|---|---:|---:|---:|---:|---:|
| Rotated | Ratio right | 8,174 | 319 | 161 | +158 | -0.05482 |
| Rotated | Ratio wrong | 1,570 | 107 | 126 | -19 | +0.02254 |
| Rotated | Plain right | 8,152 | 310 | 168 | +142 | -0.05161 |
| Rotated | Plain wrong | 1,592 | 116 | 119 | -3 | +0.00505 |
| Ordinary | Ratio right | 8,174 | 295 | 151 | +144 | -0.03035 |
| Ordinary | Ratio wrong | 1,570 | 89 | 132 | -43 | -0.44335 |
| Ordinary | Plain right | 8,152 | 288 | 158 | +130 | -0.03192 |
| Ordinary | Plain wrong | 1,592 | 96 | 125 | -29 | -0.42961 |

Against ordinary training, the aligned method gained 144 decisions where the ratio classifier was right and lost 43 where it was wrong. That recovers the published **+101**, not a second gain. On the latter group, log loss improved despite more classification errors (1.33769 vs 1.78104). Against rotation, the same group lost 19 decisions and log loss worsened slightly. Looking at loss alone would obscure the difference. The proxy’s correctness is unknowable at inference and must not become a routing or filtering rule. In a binary task this partition is an accounting identity, not causal attribution.

## Evidence and limits

The [analysis plan](PLAN.md) was fixed after the parent studies' outcomes were known but before comparing their prediction caches. We checked 24 original student caches, 16 saved lexical solver arrays, all four query hashes and all four purged memberships, not the old matched-block rosters. A separate scalar check rederived all 29,232 student decisions, 9,744 proxy decisions, conditional losses and directions. No neural checkpoints or pretrained neural outputs are needed. The operator reads only cached scores and the common training roster for fold identification and selected references. It reconstructs fold indices without labels and selects labels only for folds 1–4. No prior pilot endpoint, historical internal set, development data or official SST, IMDb or Yelp tests are involved.

The six intervals describe the conditional distribution of resampling roots with replacement within each fold. Both starts and both proxies travel together. The cached operator took powers of the empirical five-point probability polynomials using a discrete Fourier transform. The portable checker instead convolves one draw at a time, bounding discarded tail mass and checking inverse-CDF endpoints. Each agreed on all six pairs of endpoints. These are not confidence bounds for new fits, independent corpora or unseen reviews. The fits share training data, the corpus has been studied repeatedly, and short phrases or related reviews can survive the purge. No weights, row-level predictions, tokens, labels or local recovery references are included.

**Next question:** Would assigning the same target values by the ordering of a plain classifier reproduce the ratio method's gains? [Proposed matched comparison](NEXT.md) separates this question from distribution changes without declaring either method the winner. No new training has been authorized by this document or performed as part of this audit. The seed201 independent-evaluation nominee, v0.5 deployment recommendation and independent ≥90% release condition remain unchanged.

## Verification

Run inside a fresh extraction. The public checker needs only the Python standard library. The two external paths are the roots of the [PR63 results ZIP](https://pub.hyperagent.com/api/published/pbf01MAW1PDH1_FMS1EWAAJVQFC0EX/sst-lexical-complement-results-v1.zip) and [four-fold replication results ZIP](https://pub.hyperagent.com/api/published/pbf01MAW49NN5_80P51TQJNQ5WEBA7/sst-nested-replication-results-v1.zip), not their pre-fit bundles.

```sh
sha256sum -c SHA256SUMS
python -B verify_proxy.py
python -B -m unittest -v test_proxy test_interface
# Optional parent evidence checks and synthetic cache tests (latter requires NumPy):
python -B verify_proxy.py --lexical /path/to/PR63/results --students /path/to/replication/results
python -B -m unittest -v test_operator test_proxy test_interface
```

[Aggregate evidence](aggregate.json) · [Summary](summary.json) · [Portable verifier](verify_proxy.py) · [Tests](tests.log). An initial portable check rejected relative parent directory arguments containing `..`. The CLI now normalizes those directory arguments and rejects redirected destinations. Only the presentation verifier changed; no cached measurement was repeated. The standard-library verifier checks the evidence, source commitments, cohort constraints, 28 numerical rows and all interval arithmetic. With both public parent folders it additionally verifies the lineage, memberships, totals and losses. Without the original private caches it cannot authenticate the row-by-row correspondence or regenerate the cosines; it checks the recorded aggregates instead. `measure.py` and `cached_inputs.py` are for an authorized operator with the original private records, not an integration step. They require NumPy and an unused output file outside the data and source directories. See `measure.py --help`. Suggested location: `experiments/nested_lexical_proxy_audit_v1/`.

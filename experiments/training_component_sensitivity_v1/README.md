# No single linked group accounts for the PR67 accuracy gain

**The largest component contributed only three of the 101 net correct decisions gained over ordinary training.** Removing its 368 sentences from the comparison left 98 net gains in 9,008 paired decisions, or **+1.088 percentage points**. Omitting *any* one of the 4,232 represented components left a positive gain over both controls. No training record or original decision was deleted.

The [structural audit](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip) found that the largest component accounted for 97.61% of the within-component sentence pairs. But it contained only 7.55% of the query sentences. The pair count grows quadratically with group size; accuracy counts each sentence once per start. The difference between those denominators is why the large pair count did not imply a large influence on accuracy.

This is a post hoc sensitivity analysis of the original [PR67 training-fold results](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b), not a new benchmark. No model was trained or run. The two starts remain paired for each root, including roots from the same component that were queried in different folds. **Dropping observations from this calculation cannot tell us how a model trained without them would perform.**

## Where the original gain came from

The original aligned students learned from inner lexical probabilities assigned to the corresponding training inputs. Rotation reassigned the probabilities within matched strata; ordinary used only smoothed gold labels. All were standalone, randomly initialized Transformers with inherited WordPiece segmentation and no pretrained neural teacher or inference-time lexical model. The two contrasts below are aligned minus control. A positive value favors aligned for accuracy; a negative loss change favors aligned for log loss.

| Control | Subset | Decisions | Repairs / regressions | Net 601 / 607 | Net total | Δ accuracy (pp) | Δ log loss |
|---|---|---:|---:|---:|---:|---:|---:|
| Rotation | All roots | 9,744 | 426 / 287 | +68 / +71 | +139 | +1.427 | -0.04235 |
| Rotation | Largest group | 736 | 29 / 25 | +4 / +0 | +4 | +0.543 | -0.04954 |
| Rotation | Remainder | 9,008 | 397 / 262 | +64 / +71 | +135 | +1.499 | -0.04177 |
| Ordinary | All roots | 9,744 | 384 / 283 | +57 / +44 | +101 | +1.037 | -0.09689 |
| Ordinary | Largest group | 736 | 22 / 19 | +5 / -2 | +3 | +0.408 | -0.07844 |
| Ordinary | Remainder | 9,008 | 362 / 264 | +52 / +46 | +98 | +1.088 | -0.09840 |

The largest group alone was mixed against ordinary training: +5 on start 601 and −2 on start 607. Both comparisons stayed positive at both starts on the remaining 4,504 sentences. The primary PR67 comparison was against rotation; its full gain of 139 decomposes into 4 inside the largest group and 135 outside.

### Remove one whole component at a time

Each of the 4,232 calculations omitted one component on **both** starts and across all four earlier folds. We subtracted its numerator and denominator from the original totals, then independently checked every omission by adding only the components before and after it. No omitted result was chosen as a new headline accuracy.

| Control | Minimum Δ (pp) | Maximum Δ (pp) | Positive / tie / negative | At least +1.00 pp |
|---|---:|---:|---:|---:|
| Rotation | +1.3963 | +1.4987 | 4,232 / 0 / 0 | 4,232 |
| Ordinary | +1.0062 | +1.0879 | 4,232 / 0 / 0 | 4,232 |

The minimum versus ordinary was only 0.0062 points above the original one-point criterion. This is a local check, not a guarantee against multiple simultaneous omissions, a new application of the complete decision rule or evidence for a population effect of at least one point.

## What changes when whole groups are resampled?

| Control | Full Δ (pp) | PR67 paired 95% interval (pp) | Component 95% interval (pp) | Draws ≤ 0 / 20,000 |
|---|---:|---:|---:|---:|
| Rotation | +1.427 | [+0.842, +2.011] | [+0.861, +2.026] | 0 |
| Ordinary | +1.037 | [+0.482, +1.580] | [+0.498, +1.594] | 1 |

The intervals remain similar. The interval versus ordinary still includes effects below one point. Draw counts are descriptive, **not** p-values. The two resampling schemes also differ in fold allocation and quantile calculation; their small numerical differences are not an isolated causal effect of clustering.

PR67 resampled individual roots separately within each fixed fold. Here each of 20,000 draws sampled 4,232 represented components with replacement, including all their roots, original folds and both starts together. We divided the summed net changes by **twice the number of sampled roots**. This estimates a root-weighted change, not an average of component percentages. The number of roots ranged from 4,370 to 7,122 and averaged 4,873.6588. The largest group appeared zero times in 7,269 draws, once in 7,409 and two or more times in 5,322. It was never manually dropped from the bootstrap. The same draws served both comparisons. These groupings do not enforce fixed fold sizes.

The intervals use the 500th and 19,500th ordered values (one-based inverse empirical CDF). Direct indexing and a separate multiplicity calculation reproduced every numerator, sample size and occurrence count. The [frequency tables](frequencies.json) retain unordered **whole-resample** summaries only: `decision denominator:net change` maps to the number of resamples. No table entry represents a student output, individual sentence or component. The public verifier recomputes the endpoints using exact rational ordering and checks that both controls have the same distribution of denominators.

## Original standalone scores, not a new partition

| Subset | Roots | Aligned correct | Rotated correct | Ordinary correct |
|---|---:|---:|---:|---:|
| All roots | 4,872 | 8,054 (82.656%) | 7,915 (81.229%) | 7,953 (81.619%) |
| Largest group | 368 | 607 (82.473%) | 603 (81.929%) | 604 (82.065%) |
| Remainder | 4,504 | 7,447 (82.671%) | 7,312 (81.172%) | 7,349 (81.583%) |

Mean unsmoothed gold log loss:

| Subset | Aligned | Rotated | Ordinary |
|---|---:|---:|---:|
| All roots | 0.39484 | 0.43719 | 0.49173 |
| Largest group | 0.38628 | 0.43582 | 0.46472 |
| Remainder | 0.39554 | 0.43731 | 0.49394 |

### Evidence boundaries

- We fixed the [analysis plan](PLAN.md) after knowing the original outcomes and component sizes, but before joining component membership to the cached decisions. The largest component was defined by the number of PR67 query roots alone. Inputs are connected by complete contiguous containment of ≥4 pieces or identical token multisets, taking the transitive closure on the full training roster. Textual components are not known source-review IDs. Similarities can be accidental and related examples can remain in different components.
- We restored group membership only, not the structural census. Both earlier root-sharing profiles, the candidate five-block assignment commitment and all four historical query orders had to match before the row-level join. The proposed blocks served as an identity check only. **No score belongs to those proposed blocks.**
- The operator authenticated 24 original PR67 caches and independently reconstructed 29,232 hard decisions, losses, paired repairs and regressions. Only the 4,872 training references from folds 1–4 were selected. No pilot, plain-ranking, lexical proxy, development, internal evaluation or sealed SST, IMDb or Yelp test predictions were used. The uncertainty descriptions still condition on fixed fits and a repeatedly examined corpus. They omit training randomness, between-fit dependence, earlier selection and uncertainty about the grouping rule. They do not validate a new model or change the independent ≥90% release condition, seed201 nominee or v0.5 deployment recommendation.

## Verification

[Membership receipt](membership.json) · [Results and checks](results.json) · [Verifier](verify_clusters.py) · [Test record](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_clusters.py
python -B -m unittest -v test_clusters
# With both extracted public parent archives:
python -B verify_clusters.py --students /path/to/PR67/results --structural /path/to/PR72
# Additional synthetic NumPy tests:
python -B -m unittest -v test_clusters test_operator
```

The public verifier uses only the standard library. It checks the original commitments, recombination, all 16 table rows, deletion range consistency and empirical distributions. With the [PR67 results](https://pub.hyperagent.com/api/published/pbf01MAW49NN5_80P51TQJNQ5WEBA7/sst-nested-replication-results-v1.zip) and [structural study](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip), it also checks the earlier query orders, group sizes, endpoint counts, losses, paired switches and original intervals. It cannot reconstruct the original private membership, reproduce the underlying predictions, or independently recompute all omissions and component samples from public summaries. The operator did those checks before export.

`regroup.py` and `sensitivity.py` are for authorized operators with the original private roster and caches, not CI. See `--help`. The first uses NumPy, SciPy, the verified structural package, [PR64 component helper](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) and [training-content reader](https://pub.hyperagent.com/api/published/pbf01MAW5DQWV_YSTMJ6EQN7B4WAXB/sst-training-pair-novelty-v1.zip); the second verifies the resulting map and its receipt before any join. Keep that map private. No per-example rows, component membership lists, logits, labels, weights or recovery references are public. Suggested integration path: `experiments/training_component_sensitivity_v1/`.

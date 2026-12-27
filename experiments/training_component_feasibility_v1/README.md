# Five balanced training folds can keep every linked group together

**The whole-component partition passed the structural feasibility test.** Each of the five proposed blocks has 13,242 inputs, including 1,209 or 1,210 sentence roots. None of the 182,676 defined links crosses a block boundary. Two implementations produced the same partition. There is no model score for this partition.

For the original [PR67 training-fold study](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b), **8 of 4,872 omitted sentences had a direct link to a retained training input**. Another 945 appeared connected only if rows already removed by the purge were put back into the graph. Counting all 953 as direct training exposures would be incorrect.

This is a content-only census, not a model evaluation. No individual labels, predictions, teacher outputs, parameters, evaluation answers or official test inputs were read. The original results remain unchanged. Textual links do not establish shared provenance, training on evaluation labels, or statistical independence.

## What counted as a link?

A **root** is a complete training sentence. A **non-root** is another unique training input. We used 6,047 roots and 60,163 unique non-roots, excluding generated edits. We applied the [PR64 inner-fold rule](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9) to the entire roster *before* splitting, not only to the fit rows remaining in each historical fold.

- **Containment:** an entire input with at least four content WordPieces occurs contiguously inside another. Repeated occurrences count once per pair. A shared partial phrase alone is not enough unless that phrase is also a qualifying complete input in the roster.
- **Equal token multiset:** two different inputs contain the same pieces with the same multiplicities, regardless of order. Use all such pairs when checking direct neighbors. The historical compressed-star representation gives the same complete components.
- **Connected component:** all inputs reachable by following links in either direction. A long chain can group sentences with very different meanings. A word or review need not be unique to one component.

The full graph had **182,648 containment links and 28 multiset links**. It contained 19,102 connected components, 13,334 singletons and a maximum of 4,386 inputs in one component. There were 13,889 components with no complete sentence root, comprising 18,075 rows.

## Historical contact after the purge

For each of four outer folds we reconstructed the ordered query roots, the non-roots removed because their complete qualifying input occurred inside an omitted sentence, and the remaining fit set. The four categories below are mutually exclusive. We tested for a direct link first, then for a remaining path after removing the purged non-roots, and only then for a path that needed a removed row.

| Strongest link to a fit row | Query roots | Share |
|---|---:|---:|
| Direct fit neighbor | 8 | 0.164% |
| Via other omitted roots only | 0 | 0.000% |
| Removed bridge required | 945 | 19.397% |
| Separate full component | 3,919 | 80.439% |

Of the 945 removed-bridge cases, 939 had a two-edge path through one removed input and six had shortest paths of four edges in the full graph. **None of those paths survived removal of the purged rows.** For example, two long sentences can contain the same shorter input. If that shorter input is removed, the two sentences can remain related in ordinary language without either being a complete substring of the other.

| Old fold | Queries | Direct | Via queries | Removed bridge | Two-edge subset | Separate |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 3 | 0 | 265 | 263 | 976 |
| 2 | 1,205 | 2 | 0 | 212 | 209 | 991 |
| 3 | 1,209 | 2 | 0 | 232 | 232 | 975 |
| 4 | 1,214 | 1 | 0 | 236 | 235 | 977 |

### Why eight roots had 13 direct links

Each column counts links, not distinct sentences. A query can have multiple neighbors. The old rule removed non-root inputs contained in a query. It did not generally remove other complete roots or longer inputs that contained the query. **Zero** links were failures of the exclusion rule it actually applied.

| Fold | Query contains fit root | Fit root contains query | Fit non-root contains query | Query contains fit non-root | Same bag | Total |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 1 | 0 | 0 | 4 |
| 2 | 1 | 2 | 1 | 0 | 0 | 4 |
| 3 | 1 | 1 | 1 | 0 | 0 | 3 |
| 4 | 0 | 1 | 1 | 0 | 0 | 2 |

**Arithmetic context, not an adjusted estimate:** the eight directly linked sentences contributed only 16 decision slots per policy at two starts. Their own paired changes can contribute at most 16 in either direction to the published +101 net decisions over ordinary training. This says nothing about the effects of refitting on other examples. It is not a claim that a stricter study would retain the gain.

## Dependence among sentence roots

All counts use the full graph. In the PR67 row, we count only roots that were queries in folds 1–4; a path can still traverse other inputs. A component with one counted root can include many non-roots. “Cross-fold” here means that the component includes counted roots assigned to more than one old hash fold, not that a linked row was necessarily retained for learning.

| Population | Roots | Components with roots | One counted root | Multiple roots | Cross-fold components | Roots in cross-fold components | Most roots in one |
|---|---:|---:|---:|---:|---:|---:|---:|
| All training roots | 6,047 | 5,213 | 5,034 | 179 | 154 | 959 | 436 |
| PR67 query roots | 4,872 | 4,232 | 4,107 | 125 | 102 | 716 | 368 |

Of 4,872 PR67 query roots, 765 shared a component with another such root. Of those, 49 had partners only within their old fold, 188 only outside their fold and 528 both inside and outside. The remaining 4,107 had no other counted query in their component.

| Population | Unordered root pairs within an old fold | Across old folds | Total in same component |
|---|---:|---:|---:|
| All training roots | 19,704 | 77,898 | 97,602 |
| PR67 query roots | 17,290 | 51,888 | 69,178 |

**One large group dominates the pair count.** The component containing 368 counted query roots accounts for 67,528 of the 69,178 unordered pairs (97.61%). Pair counts grow quadratically. They are not counts of independent observations, related reviews or duplicate sentences. Nor are 4,232 connected groups automatically 4,232 independent examples.

## Two options for future research

### A. Keep the old queries and exclude whole components

For each old fold, remove every remaining fit row in a full component touched by any query. The extra removal is 2,231 root and 21,741 non-root **fit incidences** across four folds. This is 23,972 of 227,770 original fit incidences (10.52%), not 23,972 distinct inputs. It leaves no component shared between query and fit for the respective fold. It does not stop related queries appearing in different folds.

| Old fold | Original fit | Extra roots out | Extra non-roots out | Stricter fit | Roots in stricter fit |
|---|---:|---:|---:|---:|---:|
| 1 | 56,718 | 557 | 5,483 | 50,678 | 4,246 |
| 2 | 57,225 | 566 | 5,523 | 51,136 | 4,276 |
| 3 | 56,964 | 570 | 5,567 | 50,827 | 4,268 |
| 4 | 56,863 | 538 | 5,168 | 51,157 | 4,295 |

### B. Group first, then make five new outer blocks — recommended for a future stress test

The [fixed allocation](PLAN.md) assigns whole components, prioritizing root balance, then row balance. The query set consists only of that block's roots. The training set consists of all rows outside the block. The new IDs do not denote the old folds. Rootless groups are assigned too; the table shows how many rows this deliberately simple approach withholds even though they have no root in their component.

| New block | Query roots | All withheld rows | Components | Rootless rows withheld | Fit rows | Fit roots |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,210 | 13,242 | 3,610 | 4,482 | 52,968 | 4,837 |
| 1 | 1,209 | 13,242 | 3,866 | 3,381 | 52,968 | 4,838 |
| 2 | 1,210 | 13,242 | 3,882 | 3,511 | 52,968 | 4,837 |
| 3 | 1,209 | 13,242 | 3,874 | 3,382 | 52,968 | 4,838 |
| 4 | 1,209 | 13,242 | 3,870 | 3,319 | 52,968 | 4,838 |

Each input belongs to exactly one block and each complete root is queried once. No full component and no defined edge crosses blocks. Both size criteria passed the fixed ±5% tolerance. Ordering components by root count put the largest root group in the first block: its 436 roots make up about 36% of that block's 1,210 queries. **Balanced counts do not imply comparable content.** Class balance was not checked and no attempt was made to choose an easier block. Any future estimate should report all blocks and component-sensitive uncertainty rather than select a favorable fold.

This is feasibility of a **partition**, not validation of a classifier or evidence that the complete future training run fits current resource limits. A comparison would require newly trained students and controls on the new memberships; do not transfer old predictions to new folds. The original test and development boundaries stand. Seed201, v0.5 and the requirement of independently defensible ≥90% before a new model release remain unchanged.

## How the census was checked

Two independent edge enumerations (slices and trie) agreed, as did sorted-token and count-based signatures. We compared PR64 star union-find, sparse graph components with all multiset pairs, and explicit adjacency traversal. After restriction we rebuilt bag stars rather than relying on a possibly removed center. The induced fit-only graphs reproduced all four prior component counts, largest sizes, singletons, containment counts and star links. Multi-source graph distances and reconstructed components independently agreed on historical paths. A priority queue and a separate minimum-load scan reproduced the new allocation exactly.

Only the [training-content reader](https://pub.hyperagent.com/api/published/pbf01MAW5DQWV_YSTMJ6EQN7B4WAXB/sst-training-pair-novelty-v1.zip), immutable [PR64 helper](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) and [PR66 roster commitments](https://pub.hyperagent.com/api/published/pbf01MAW2M3SN_0PK1A3ADK6YQ4S49/sst-nested-replication-prefit-v1.zip) were needed in addition to private content. The previously verified membership receipt binds the [PR53](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) and [PR63](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) fit cohorts. The check concerns sorted membership and ordered queries, not the label-dependent training permutation. No per-input membership, assignment, text, token IDs or weight files are distributed.

[Aggregate](aggregate.json) · [Pooled counts](totals.json) · [Portable verifier](verify_structure.py) · [Regression log](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_structure.py
python -B -m unittest -v test_graph test_structure
# Optional checks with extracted public records:
python -B verify_structure.py --rosters /path/to/PR66/nr-code/rosters.json \
  --membership /path/to/pair-novelty/membership.json \
  --components /path/to/PR64/nested-student/components.py
# Full suite including artificial sparse-graph and heap tests (NumPy and SciPy):
python -B -m unittest -v test_graph test_structure test_operator
```

The standard-library checker verifies file and source commitments, aggregate identities, the split decision and 25 numerical rows. With the external inputs it also checks the structural parent records. It cannot recreate private edges or prove per-input assignments from summary counts alone. `census.py` is for authorized operators only. It requires NumPy, SciPy, the content-only training cache, original helper directories and an unused output file. Use `--help` for its five path arguments. It is not a CI step. Suggested destination: `experiments/training_component_feasibility_v1/`.

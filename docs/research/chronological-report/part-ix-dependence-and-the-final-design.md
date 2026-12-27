[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-ix-dependence-and-the-final-design"></a>

# Part IX. Dependence and the final design

A lexical method can transfer information to a compact Transformer and still be evaluated under an incomplete notion of independence. The final research question was therefore narrower than “can a Transformer reach 90%?” It was whether the aligned-versus-control advantage would survive a partition that held out every connected input under a specified structural graph. The project measured several prerequisites for that question. It never obtained the final answer.

## 48. A graph over the complete training roster

**27 Dec · 16:35 report UTC · Structural census only; no predictions or gold answers needed.** Rather than assume every overlap was an implementation bug, the audit distinguished the historical purge definition from a stronger full-graph definition. It classified contact that survived the actual procedure separately from paths that existed only if removed rows were put back. This is the evidence needed to discuss what the prior protocol did and did not promise.

**Evidence:** [PR72](https://github.com/maxxie114/sentiment-transformer-experiment/pull/72) · [experiments/training_component_feasibility_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/README.md) · `aggregate.json` · `census.py` · `graph_tools.py`

A **root** is a complete training sentence. A **non-root** is another unique training input. We used 6,047 roots and 60,163 unique non-roots, excluding generated edits. We applied the PR64 inner-fold rule to the entire roster *before* splitting, not only to the fit rows remaining in each historical fold.

- **Containment:** an entire input with at least four content WordPieces occurs contiguously inside another. Repeated occurrences count once per pair. A shared partial phrase alone is not enough unless that phrase is also a qualifying complete input in the roster.
- **Equal token multiset:** two different inputs contain the same pieces with the same multiplicities, regardless of order. Use all such pairs when checking direct neighbors. The historical compressed-star representation gives the same complete components.
- **Connected component:** all inputs reachable by following links in either direction. A long chain can group sentences with very different meanings. A word or review need not be unique to one component.

The full graph had **182,648 containment links and 28 multiset links**. It contained 19,102 connected components, 13,334 singletons and a maximum of 4,386 inputs in one component. There were 13,889 components with no complete sentence root, comprising 18,075 rows.

For each of four outer folds we reconstructed the ordered query roots, the non-roots removed because their complete qualifying input occurred inside an omitted sentence, and the remaining fit set. The four categories below are mutually exclusive. We tested for a direct link first, then for a remaining path after removing the purged non-roots, and only then for a path that needed a removed row.

| Strongest link to a fit row | Query roots | Share |
|---|---:|---:|
| Direct fit neighbor | 8 | 0.164% |
| Via other omitted roots only | 0 | 0.000% |
| Removed bridge required | 945 | 19.397% |
| Separate full component | 3,919 | 80.439% |

Of the 945 removed-bridge cases, 939 had a two-edge path through one removed input and six had shortest paths of four edges in the full graph. **None of those paths survived removal of the purged rows.** For example, two long sentences can contain the same shorter input. If that shorter input is removed, the two sentences can remain related in ordinary language without either being a complete substring of the other.

### Why eight roots had 13 direct links

Each column counts links, not distinct sentences. A query can have multiple neighbors. The old rule removed non-root inputs contained in a query. It did not generally remove other complete roots or longer inputs that contained the query. **Zero** links were failures of the exclusion rule it actually applied.

| Fold | Query contains fit root | Fit root contains query | Fit non-root contains query | Query contains fit non-root | Same bag | Total |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 1 | 0 | 0 | 4 |
| 2 | 1 | 2 | 1 | 0 | 0 | 4 |
| 3 | 1 | 1 | 1 | 0 | 0 | 3 |
| 4 | 0 | 1 | 1 | 0 | 0 | 2 |

**Arithmetic context, not an adjusted estimate:** the eight directly linked sentences contributed only 16 decision slots per policy at two starts. Their own paired changes can contribute at most 16 in either direction to the published +101 net decisions over ordinary training. This says nothing about the effects of refitting on other examples. It is not a claim that a stricter study would retain the gain.

| Population | Roots | Components with roots | One counted root | Multiple roots | Cross-fold components | Roots in cross-fold components | Most roots in one |
|---|---:|---:|---:|---:|---:|---:|---:|
| All training roots | 6,047 | 5,213 | 5,034 | 179 | 154 | 959 | 436 |
| PR67 query roots | 4,872 | 4,232 | 4,107 | 125 | 102 | 716 | 368 |

**One large group dominates the pair count.** The component containing 368 counted query roots accounts for 67,528 of the 69,178 unordered pairs (97.61%). Pair counts grow quadratically. They are not counts of independent observations, related reviews or duplicate sentences. Nor are 4,232 connected groups automatically 4,232 independent examples.

### Two options for future research

### A. Keep the old queries and exclude whole components

For each old fold, remove every remaining fit row in a full component touched by any query. The extra removal is 2,231 root and 21,741 non-root **fit incidences** across four folds. This is 23,972 of 227,770 original fit incidences (10.52%), not 23,972 distinct inputs. It leaves no component shared between query and fit for the respective fold. It does not stop related queries appearing in different folds.

| Old fold | Original fit | Extra roots out | Extra non-roots out | Stricter fit | Roots in stricter fit |
|---|---:|---:|---:|---:|---:|
| 1 | 56,718 | 557 | 5,483 | 50,678 | 4,246 |
| 2 | 57,225 | 566 | 5,523 | 51,136 | 4,276 |
| 3 | 56,964 | 570 | 5,567 | 50,827 | 4,268 |
| 4 | 56,863 | 538 | 5,168 | 51,157 | 4,295 |

### B. Group first, then make five new outer blocks — recommended for a future stress test

The fixed allocation assigns whole components, prioritizing root balance, then row balance. The query set consists only of that block's roots. The training set consists of all rows outside the block. The new IDs do not denote the old folds. Rootless groups are assigned too; the table shows how many rows this deliberately simple approach withholds even though they have no root in their component.

| New block | Query roots | All withheld rows | Components | Rootless rows withheld | Fit rows | Fit roots |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,210 | 13,242 | 3,610 | 4,482 | 52,968 | 4,837 |
| 1 | 1,209 | 13,242 | 3,866 | 3,381 | 52,968 | 4,838 |
| 2 | 1,210 | 13,242 | 3,882 | 3,511 | 52,968 | 4,837 |
| 3 | 1,209 | 13,242 | 3,874 | 3,382 | 52,968 | 4,838 |
| 4 | 1,209 | 13,242 | 3,870 | 3,319 | 52,968 | 4,838 |

Each input belongs to exactly one block and each complete root is queried once. No full component and no defined edge crosses blocks. Both size criteria passed the fixed ±5% tolerance. Ordering components by root count put the largest root group in the first block: its 436 roots make up about 36% of that block's 1,210 queries. **Balanced counts do not imply comparable content.** Class balance was not checked and no attempt was made to choose an easier block. Any future estimate should report all blocks and component-sensitive uncertainty rather than select a favorable fold.

## 49. Could one large component explain the earlier effect?

**27 Dec · 16:38–16:40 UTC · Existing PR67 decisions regrouped, not retrained.** The graph suggested a direct stress test of the earlier paired accuracy contrast. If one linked set supplied most of the gain, resampling isolated sentences could be misleading even about the direction. The study omitted each represented group and separately resampled groups. Neither operation can change which examples were available when the historical models trained.

**Evidence:** [PR73](https://github.com/maxxie114/sentiment-transformer-experiment/pull/73) · [experiments/training_component_sensitivity_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md) · `results.json` · `frequencies.json`

**The largest component contributed only three of the 101 net correct decisions gained over ordinary training.** Removing its 368 sentences from the comparison left 98 net gains in 9,008 paired decisions, or **+1.088 percentage points**. Omitting *any* one of the 4,232 represented components left a positive gain over both controls. No training record or original decision was deleted.

The largest group alone was mixed against ordinary training: +5 on start 601 and −2 on start 607. Both comparisons stayed positive at both starts on the remaining 4,504 sentences. The primary PR67 comparison was against rotation; its full gain of 139 decomposes into 4 inside the largest group and 135 outside.

Each of the 4,232 calculations omitted one component on **both** starts and across all four earlier folds. We subtracted its numerator and denominator from the original totals, then independently checked every omission by adding only the components before and after it. No omitted result was chosen as a new headline accuracy.

| Control | Minimum Δ (pp) | Maximum Δ (pp) | Positive / tie / negative | At least +1.00 pp |
|---|---:|---:|---:|---:|
| Rotation | +1.3963 | +1.4987 | 4,232 / 0 / 0 | 4,232 |
| Ordinary | +1.0062 | +1.0879 | 4,232 / 0 / 0 | 4,232 |

The minimum versus ordinary was only 0.0062 points above the original one-point criterion. This is a local check, not a guarantee against multiple simultaneous omissions, a new application of the complete decision rule or evidence for a population effect of at least one point.

| Control | Full Δ (pp) | PR67 paired 95% interval (pp) | Component 95% interval (pp) | Draws ≤ 0 / 20,000 |
|---|---:|---:|---:|---:|
| Rotation | +1.427 | [+0.842, +2.011] | [+0.861, +2.026] | 0 |
| Ordinary | +1.037 | [+0.482, +1.580] | [+0.498, +1.594] | 1 |

The intervals remain similar. The interval versus ordinary still includes effects below one point. Draw counts are descriptive, **not** p-values. The two resampling schemes also differ in fold allocation and quantile calculation; their small numerical differences are not an isolated causal effect of clustering.

PR67 resampled individual roots separately within each fixed fold. Here each of 20,000 draws sampled 4,232 represented components with replacement, including all their roots, original folds and both starts together. We divided the summed net changes by **twice the number of sampled roots**. This estimates a root-weighted change, not an average of component percentages. The number of roots ranged from 4,370 to 7,122 and averaged 4,873.6588. The largest group appeared zero times in 7,269 draws, once in 7,409 and two or more times in 5,322. It was never manually dropped from the bootstrap. The same draws served both comparisons. These groupings do not enforce fixed fold sizes.

## 50. What changed under whole-component withholding?

**27 Dec · 16:47–16:51 reporting window UTC · Ten newly fitted sparse models, no Transformer score.** The first fresh fit on the new blocks was deliberately a simpler model. The analysis separated a **common-query** comparison, which could be paired to historical lexical predictions, from the descriptive all-root new-partition total. It could identify that the task changed for the lexical classifiers. Because the available fit changed as well, it could not attribute the entire change to a single kind of exposure.

**Evidence:** [PR74](https://github.com/maxxie114/sentiment-transformer-experiment/pull/74) · `experiments/training_grouped_lexical_v1/prefit/` · `results/README.md` · `results.json`

One decision per complete training sentence. Each row compares the **same method and same query roots** across two different training rosters. A repair is a previously incorrect decision that became correct. A regression is the reverse. Positive accuracy changes would favor grouping. Old folds 1–4 supply the comparison; no old fold-0 output was used.

| View | Historical fully purged | Whole component | Repairs / regressions | Net | Change (pp) | Component 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | 4,087/4,872 (83.888%) | 4,020/4,872 (82.512%) | 140 / 207 | -67 | -1.375 | [-2.106, -0.579] |
| Plain | 4,076/4,872 (83.662%) | 4,022/4,872 (82.553%) | 106 / 160 | -54 | -1.108 | [-1.998, -0.225] |

Mean gold log loss also worsened; lower is better.

| View | Historical | Grouped | Change |
|---|---:|---:|---:|
| Ratio | 0.36672 | 0.39092 | +0.02420 |
| Plain | 0.38045 | 0.40093 | +0.02048 |

The grouped run queried all **6,047** complete training sentences once each. These pooled scores have a different denominator from the paired historical comparison. Do not subtract these values from the historical 4,872-root scores. No block, threshold or learner was selected after observing outcomes.

| New block | Ratio correct | Ratio loss | Plain correct | Plain loss |
|---|---:|---:|---:|---:|
| 0 | 960/1,210 (79.339%) | 0.44727 | 982/1,210 (81.157%) | 0.42224 |
| 1 | 986/1,209 (81.555%) | 0.38587 | 998/1,209 (82.548%) | 0.39468 |
| 2 | 1,029/1,210 (85.041%) | 0.35384 | 1,025/1,210 (84.711%) | 0.36807 |
| 3 | 1,000/1,209 (82.713%) | 0.39376 | 980/1,209 (81.059%) | 0.41953 |
| 4 | 1,001/1,209 (82.796%) | 0.39057 | 1,005/1,209 (83.127%) | 0.39848 |
| Total | 4,976/6,047 (82.289%) | 0.39426 | 4,990/6,047 (82.520%) | 0.40060 |

The ratio classifier had 4,976 correct and the plain classifier 4,990 over all 6,047 new queries. Counts were balanced by the component assignment, not by the answer distribution. Class balance across blocks could still differ.

- The historical fully purged protocol removed qualifying non-roots inside query sentences. The new whole-component partition assigns whole groups connected by complete containment of inputs with at least four content WordPieces or identical token multisets. No such component crosses blocks. These groups are not known review IDs.
- Training size changes as well. The four old fits averaged 56,942.5 inputs. Each new fit had 52,968, about **6.98% fewer** compared with that unweighted mean. Each new block also withheld 3,319–4,482 rows in components with no complete sentence root. Thus these measurements do not isolate the effect of structural links, establish leakage or show how a Transformer will respond. That motivated the rootless-component control in the next section.
- The PR67 component sensitivity study changed how *existing student decisions* were summarized. Here the lexical learners were **refit** on different inputs. The two studies answer different questions. It would be incorrect to subtract this loss from a student score, or to claim the previous student improvement disappears.
- These are adaptive training-fold diagnostics, not independent validation. The vocabulary uses inherited WordPiece segmentation, but there is no neural teacher, pretrained parameter, student inference or ensemble. The historical internal, development, original SST, IMDb and Yelp tests remain closed. Seed201, v0.5 and the independent ≥90% release requirement remain unchanged.

## 51. Returning groups that have no query root

**27 Dec · 16:51–16:53 UTC · Ten further sparse fits, a separate control.** A connected group containing no root cannot contribute a complete query sentence. Withholding it therefore removes some material for balance even when it cannot be the source of a direct query connection under the graph. Restoring these rows asked how much of the previous decline this particular reduction in training material could explain. The project did not choose whichever version gave the best lexical score as the student protocol.

**Evidence:** [PR75](https://github.com/maxxie114/sentiment-transformer-experiment/pull/75) · `experiments/training_rootless_control_v1/prefit/` · `results/README.md` · `results.json`

The five grouped fits each withheld 13,242 inputs, including some rootless groups. We restored only the rootless rows that each fit had omitted. The same 18,075 rows from 13,889 groups now appear in every fit. We did **not** add 18,075 new examples to each fit. Each of these rows was absent from just one of the original five fits.

All five query sets and all root-bearing groups kept their prior assignments. No held root-bearing component or defined link crossed into its fit. The rootless groups are now shared training data rather than part of a five-way holdout. The intervention changes training size and composition together. It does not identify the value of arbitrary extra rows, prove that all examples are independent, or isolate leakage.

| View | Grouped correct | Restored correct | Repairs / regressions | Net | Δ accuracy (pp) | Component 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | 4,976 (82.289%) | 4,993 (82.570%) | 69 / 52 | +17 | +0.281 | [-0.066, +0.643] |
| Plain | 4,990 (82.520%) | 4,993 (82.570%) | 63 / 60 | +3 | +0.050 | [-0.307, +0.419] |

The two learners reached the same correct count; that does not mean their decisions were identical. Ratio improved accuracy on four blocks and mean log loss on all five. Plain improved accuracy on three, tied on one and declined on one. Both pooled loss changes favored restoration, but neither accuracy interval excludes zero.

| View | Grouped loss | Restored loss | Δ loss | Blocks with positive accuracy change |
|---|---:|---:|---:|---:|
| Ratio | 0.39426 | 0.39164 | -0.00262 | 4/5 |
| Plain | 0.40060 | 0.39798 | -0.00261 | 3/5 |

This calculation uses only the **4,872 original nonpilot queries** in old folds 1–4. The comparator is the earlier fully purged PR63 fit, not a matched-block model. The two populations differ, which is why the primary +17 and the recovery numerator +19 are different. For ratio, 4,087 → 4,020 → 4,039 means **−67 + 19 = −48**. We measure a net count, not how many specific prior failures were reversed.

| View | Purged correct | Grouped correct | Restored correct | Net regained | Fraction regained | Still vs. purged |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | 4,087 | 4,020 | 4,039 | +19 | 28.36% | -48 |
| Plain | 4,076 | 4,022 | 4,029 | +7 | 12.96% | -47 |

The prespecified descriptive half-recovery flag is **false** for ratio. The interval on the restoration change starts at exactly zero in this subset. The negative residuals versus the historical fits persist for both methods. The half-recovery rule uses the point count only; it does not establish a population bound. In particular, the residual is not a causal estimate of the effect of taking away related inputs.

| View | Paired comparison | Repairs / regressions | Δ accuracy (pp) | Component 95% interval (pp) | Δ loss |
|---|---|---:|---:|---:|---:|
| Ratio | Restored − grouped | 60 / 41 | +0.390 | [+0.000, +0.784] | -0.00302 |
| Ratio | Restored − purged | 134 / 182 | -0.985 | [-1.691, -0.224] | +0.02118 |
| Plain | Restored − grouped | 53 / 46 | +0.144 | [-0.261, +0.551] | -0.00320 |
| Plain | Restored − purged | 92 / 139 | -0.965 | [-1.866, -0.090] | +0.01728 |

The 67-decision historical ratio decline would have needed 34 recovered decisions to reach the descriptive halfway mark. It recovered 19. The plain rule regained seven of 54. These are net counts on the common population.

The original PR72 split was retained for the grouped Transformer comparison. This control provides little basis for changing that split to favor a higher score. It does not show that the split is optimal. Test students against controls on identical memberships or do not draw a student conclusion. Do not transfer lexical accuracies or subtract the historical residual from previous student results.

## 52. A structurally valid plan that could not yet run

**27 Dec · 16:57 preflight UTC · Outcome-blind structural and resource checks.** **Historical status:** the design was feasible, but the original admission failed. The measurements in this section describe the preflight; they are not the later production run. The compiler did not fit a student or consult evaluation answers. It used the original five-block assignment with rootless components withheld. Its distinction between an ordinal in the complete roster, a local fit slot and an actual outer block ID would matter on every training pass.

**Evidence:** [PR76](https://github.com/maxxie114/sentiment-transformer-experiment/pull/76) · [experiments/training_grouped_student_preflight_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md) · `preflight.json` · `build_rosters.py` · `contracts.py`

An outer block withholds 13,242 inputs, including its assigned groups that contain no complete sentence. A student trains only on the other 52,968 inputs. For each block, five fresh lexical learners would each predict the inputs in one held inner group, having fit on the other four. Each outer fit input receives exactly one target. A **slot** is the position within one sorted complement. A **global ordinal** is the position in the full 66,210-input training roster. The two coordinate systems have separate commitments.

| Outer block | Query roots | Fit roots | Fit components | Largest fit group (rows) | Roots per inner holdout |
|---|---:|---:|---:|---:|---:|
| 0 | 1,210 | 4,837 | 15,492 | 609 | 946–991 |
| 1 | 1,209 | 4,838 | 15,236 | 4,386 | 951–1,027 |
| 2 | 1,210 | 4,837 | 15,220 | 4,386 | 934–1,062 |
| 3 | 1,209 | 4,838 | 15,228 | 4,386 | 923–1,049 |
| 4 | 1,209 | 4,838 | 15,232 | 4,386 | 915–1,064 |

All five inner allocations have receiving sizes **10,594 / 10,594 / 10,594 / 10,593 / 10,593**. The corresponding teacher fit sizes are 42,374 or 42,375. Across the 25 teachers the plan contains 1,059,360 fit-row occurrences and 264,840 receiving slots. These are not unique corpus sizes. Every full component, singleton and graph edge occurs in exactly four outer complements. The largest 4,386-row component is held out by block 0 and remains intact in each of the other four fits. Equal row counts do not imply equal difficulty or balanced labels.

The operator used PR64's two relation enumerations and graph algorithms on each complement. Separately it restricted the full graph, remapped ordinals to fit slots and reallocated whole components using a priority queue. Every teacher's held and fit hashes and every local assignment agreed. Each held row is outside its teacher's fit, and no outer query is in either teacher set. No real teacher has produced a target yet.

Before splitting by fit label, pool rows by inner fold, root status and exact content length. A singleton cannot move. Two rows may become two singletons under binary labels. A pool of three or more can lose at most one movable row to a singleton. This gives bounds on the number of slots that the fixed half-rotation can permute under **any** binary labels.

Across blocks, the smallest guaranteed movable fraction before the probability check is 98.87% of 52,968. A moved row can receive the *same* probability. The later manipulation check therefore still requires at least 42,375 actual changes greater than 0.00001 **and** a mean absolute shift strictly greater than 0.03 in each block. No reroll or block selection.

### Optimizer schedule: the short batch is not necessarily last

Each pass is **275 × 192 + 168 = 52,968** rows, or 276 updates. The length-sorted pools are partitioned first, then the list of batches is shuffled. The single short batch can occur anywhere within its pass. The table records one-based optimizer steps and padded input positions over four passes per start. All three treatments in a triplet share these commitments.

Pass boundaries are 276, 552, 828 and 1,104. The record at 552 is a trace digest, **not** a resumable midpoint. The only saved recovery state per arm is terminal, at 1,104. The zero-based warmup has 88 updates. Both updates 88 and 89 in one-based numbering use 0.002; the final rate is 0.0004. The complete grid would consume 33,120 optimizer updates, 6,356,160 training-row occurrences and 99,700,056 padded positions, including 84,319,008 nonpadding positions (15.43% padding). The three methods each have 12,094 planned evaluation decisions. This is 36,282 planned decisions, not 36,282 independent sentences.

Two float64 margin arrays per teacher need 4,237,440 raw bytes in total, or approximately 4,300,800 with 128-byte headers and allocation in 4 KiB blocks. Eight MB leaves room for records and allocation overhead. Stop if the actual staging budget is exceeded. Recheck free bytes after staging and before every student. Only a verified complete prefix reduces the number of outstanding terminal allowances. Do not count filenames or projected reclamation. A single-transfer allowance does not cover accumulating verification copies. The execution plan must show how private round trips stay bounded without relying on unauthorized deletion.

Reference timing came from a prior synthetic probe: 53.989 seconds per 1,188 updates, scaled to 50.171 seconds per 1,104 updates. The padded checks were 87.257 seconds per arm and 47.628 per two-pass segment. They excluded data reconstruction, teachers, durability checks, evaluation and auditing. The preflight also caught an interface error: PR64 stored starts under `plans` and `initial`, not a top-level `seeds` array. Correcting that structural check did not change a trained model.

## 53. The execution adapter and what synthetic success meant

**27 Dec · 17:04–17:10 UTC · Artificial data and an operator transport exercise only.** The execution adapter made the preflight plan enforceable. The following evidence is specifically the development-time evidence. It includes two pristine architecture checks, small artificial training jobs and a separate full-sized **arithmetic** fixture. A phase with 36,282 generated decisions existed, but none was a real decision of the 30 models that later trained. It would be a serious reporting error to move those generated outcomes into a real result table.

**Evidence:** [PR77](https://github.com/maxxie114/sentiment-transformer-experiment/pull/77) · [experiments/training_grouped_student_adapter_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/README.md) · `RUNBOOK.md` · `protocol.json` · `synthetic.json` · `admission.json`

### Synthetic evidence only

| Check | Result |
|---|---|
| Original runtime and initialization | Two untrained 1,062,786-parameter starts, seeds 601 and 607, reproduced their original commitments. Runtime, CPU build and 73 PR27 modules matched. No real example was passed through them. |
| End-to-end artificial panel | 600 generated symbol sequences including 300 query roots, five blocks, 25 new synthetic cross-fits with two solvers, 30 small Transformers, 360 total optimizer steps, 90 closed reservations. |
| Interruption and recovery | Stopped after five complete arms. Reopened and verified the prefix before completing the other 25. Checked all 30 terminal model, optimizer, RNG and stream records. Tested 30 returned byte streams via in-memory pipes, not a remote private-storage service. |
| Joint scoring | Required all 30 state witnesses. Froze before evaluation. Two numerical implementations agreed on 1,800 synthetic decisions and 20,000 whole-component draws. |
| Independent full-size evaluation stress test | Artificial logits and answers at the exact 36,282-decision scale. Both implementations matched on 5,213 components, 20,000 resamples, both sets of 5,213 leave-one-component-out comparisons and the largest-group exclusion. No model inference was used in this test. |
| Negative cases | 17 end-to-end failures rejected, including a wrong optimizer step, clock overrun, altered completion evidence, wrong backup bytes, missing witnesses, a second writer, partial freeze and repeated stage calls. |
| Separate regression suite | 45 standard-library tests; 91 total tests with NumPy. The 17 end-to-end scenarios are separate, not counted again as unit tests. |

The small fixture uses an 8-wide, two-layer network with a 176-entry artificial vocabulary. It verifies the execution path rather than a score. It does **not** establish 33,120-step timing, real optimization behavior, target variation, future private backup availability or student performance. Separate full-size generated decisions test the statistics, not learning. Neither test uses development answers, official SST, IMDb or Yelp tests, prior pilot endpoints, teacher outputs or historical decision caches.

The real adapter bound the exact data roster, complete-component allocations, actual block IDs, all optimizer clocks and separate target traces. Two numerical implementations were prepared: array aggregation versus independently reconstructed scalar decisions, grouped resampling by direct indexing versus multiplicities, and separate omission calculations. The live evaluation stage that would have compared them never ran.

### Two different failures in development

The first parent-directory call passed arguments in the wrong positional order. A protocol hash check failed before model initialization. Binding the parents by name corrected that problem. The first complete tiny panel was then followed by a change that placed construction of the supervision and batch traces inside the recorded setup reservation. A subsequent toy run stopped because the negative-test helper lacked an assertion import. A clean run after that correction rejected all 17 injected faults and reproduced the original 30 tiny model identities. The failed attempts were retained, not silently promoted into successful evidence. These involved invented examples only.

At the recorded read-only admission snapshot, free space was 1,053,839,360 bytes. The full initial requirement was 1,458,500,000 bytes. The shortfall was **404,660,640 bytes**. A separate empty sentinel test confirmed refusal before output creation or input access. This is why PR77’s archived README and admission record said blocked. The later production lock and actual measured capacity supersede that historical status; the original negative check was not edited.

### A live storage exercise on invented bytes

The transport trial used an 8,193-byte deterministic, explicitly non-model object saved to private storage. A strict direct-response assumption first rejected a redirect without issuing a witness. The transport was corrected to accept one checked HTTPS storage redirect, then validate the response status, exact length, terminal end of stream and precommitted content digest. The observed return used three chunks of at most 4,096 bytes. The receiving side used the unchanged PR77 byte-receipt and witness functions on a pipe. One valid receipt correctly failed to satisfy a 30-object panel requirement.

A separate 1,641-byte private custody index was checked in bounded memory. A later process obtained the same stored test object after the first temporary access path had been revoked, using the independently anchored metadata rather than the original local input. Each of the three temporary entry points returned HTTP 404 on the recorded post-revocation check. The procedure left no accumulated return downloads. Fifteen offline transport cases also passed. The trial did not establish a long-term storage guarantee, guarantee performance at real checkpoint size, or prove that every object in a future run would be successfully recovered. It showed that one bounded return was operationally possible. The index and links are not public research evidence and are not included here.

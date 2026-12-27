[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-iv-matched-continuations"></a>

# Part IV. Matched continuations

## 13. Terra: can regularization alter a mature decision boundary?

**27 Dec · 00:48–01:09 UTC.** The continuation inherited a fixed trained candidate, not a blank slate. Its 143 misses on 872 examples already reflected many shared training decisions. Very short continuation arms often move confidence more than classification. The first Terra experiments therefore deserve to be read in integer decisions as well as percentages.

### 13.1 Two dropout views and a self-anchor

`rdrop_continuation.py` uses two stochastic passes. Agreement regularization penalizes inconsistency between the two predictive distributions on the same input. The matched control is also a two-pass computation. This matters: comparing two stochastic losses to a single pass would mix consistency regularization with variance reduction from averaging. The configuration used seeds 401 and 409, batch 96, LR 0.000065, decay 0.02, label smoothing 0.025, self-anchor weight 0.30, temperature 2.5 and R-Drop weight 0.5 for one epoch. The anchor is the original student’s frozen prediction, distinct from the externally pretrained teacher.

| Matched root experiment | First start, correct / 872 | Second start, correct / 872 | Interpretation |
|---|---:|---:|---|
| Two-pass comparison | 731 | 727 | Common control |
| Dropout consistency | 731 | 727 | Tied both on count, not necessarily item for item |
| Gold only, no self-anchor | 730 | 727 | −1 and 0 |
| Pretrained teacher as root target | 726 | 726 | −5 and −1 |

Two other hypotheses were thus testable using the original controls. Removing the anchor asked whether preserving the existing student distribution was suppressing beneficial movement. Substituting the external teacher asked whether the source of the soft root target was the important part. Neither produced an advantage. Sharing a control avoids recomputation but makes the estimates dependent; these are not three independent comparison studies whose evidence can be combined by counting wins.

A saved-output comparison showed that **119 of the original 143 mistakes** were also missed by all eight continuation endpoints in that group. A stable error can represent shared model bias, insufficient context, label ambiguity or simply the narrowness of the interventions. Treating these rows as provably impossible would be incorrect. A much broader comparison later revisited precisely this issue.

**Records:** PR16–17 integration interval; [src/cpu_sentiment/rdrop_continuation.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/rdrop_continuation.py), `anchor_ablation.py`, `teacher_root_ablation.py`, [docs/research/SST_RDROP_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_RESULTS.md); `sst-cpu-consistency-source-report.zip`, `sst-teacher-root-source-report.zip`, `sst-reused-dev-error-overlap.zip`. A report of a proposed continuation time was superseded by cancellation of the duplicate. It was not a second run of these arms.

## 14. Contrastive losses: semantic class or sentence identity?

**01:12–02:00 UTC · PRs 18–21.** Mapping many positive sentences toward a single positive region and many negative ones toward a negative region could help linear separation. It could also compress useful distinctions inside each class. The project compared two notions of positive pairs and measured a representation statistic as well as accuracy.

### 14.1 Supervised contrastive versus instance positives

The supervised objective normalized representations from two dropout views, masked each vector’s self-comparison and treated same-label views as positives. The implementation used temperature 0.3 and a contrastive weight of 0.1 on top of the base supervised/anchor loss. The instance objective instead made the second view of the **same sentence** the positive for the first and vice versa. Other sentences, even those with the same polarity, were alternatives. Gold labels still entered CE. An early audit description blurred this distinction and was corrected before the final lock.

| Study | Results at the two starts | Paired controls | Interpretation |
|---|---|---|---|
| Supervised contrastive | 729; 724 | 731; 727 | Both below their controls |
| Instance contrastive | 729; 733 | 731; 727 | −2 at one start, +6 at the other |
| New seeds 419; 421 | 728; 731 | 728; 729 | Tie and +2; mean +0.11 pp |
| Separate width-192 lineage, 431; 433 | 688; 686 | 688; 689 | Tie and −3; mean −0.17 pp |

The instance nominee from the first pair was 733/872, 84.06%. Rather than select that favorable trajectory after observing the divergence, the project ran fresh continuation seeds. Their interval was **[−0.46, +0.69] pp**. The separate-lineage interval was **[−0.46, +0.11] pp**. The latter line used the earlier pretext-derived expanded epoch-3 model described in Section 10.3. A different original initialization supplied a robustness comparator, but seeds 431 and 433 still started from the same already trained width-192 checkpoint.

### 14.2 A measurement moved reliably; accuracy did not

Class-centered effective rank increased in the instance studies. Centering removes part of the trivial separation between a positive mean and a negative mean; rank then describes how representation variance is spread across directions within classes. An increase is consistent with a geometry that has not collapsed as much along a few directions. It is not proof that information useful on new movie sentences was retained. A richer representation can be rich in unhelpful distinctions. The matched replications did not establish a consistent predictive advantage.

### 14.3 What independent code reviews corrected

Pre-fit checks identified gaps between naming and identity. A checkpoint can be called a frozen seed while its inference bundle, tokenizer or optimizer differs from the source named in its metadata. A cached anchor can be syntactically valid but derived from another network. A reference can have identical class counts yet refer to differently ordered rows. The hardened runners tied actual bundle bytes to the freeze, checked the anchor lineage, used paired random-number traces and compared saved endpoints to optimizer snapshots. The replication and transfer reports describe four frozen endpoints each. These checks improve confidence about what was measured. They do not make a familiar dev set independent.

**Evidence:** `supcon_root.py`, `supcon_geometry.py`, `supcon_within.py`, `instance_root.py`, `instance_geometry.py`, `instance_replication.py`, `replication_geometry.py`, `instance_transfer.py`, `transfer_geometry.py`; archived `sst-{supcon-root,instance-root,instance-replication,instance-transfer}-source-report.zip`. The aggregate account does not claim to recover individual representation eigenvalues not preserved in the working summaries.

## 15. True siblings, gold phrases and four target sources

### 15.1 Three-node composition, 02:04–02:32 UTC · PR22

The earlier parent–child ranking test could not isolate how two children combine. The three-node study aligned all 8,544 training roots and excluded 20 ambiguous-root rows in its stricter alignment audit. It retained **1,024 triples in 512 matched blocks**. The relation used an actual parent and two children or a matched swap. A treatment that changed the words seen by the model could be confounded with data quantity or vocabulary; here the relation term, not the ordered input roster, was the experimental difference.

The source configuration specified 16 triples from eight blocks plus 48 replay roots per batch, one epoch, seeds 449 and 457, LR 0.000065, anchor weight 0.30, node CE weight 0.30, relation weight 0.15 and a soft margin of 0.5. Five-grade annotations provided relational information; the inference output remained binary. `relation_loss` uses a signed difference and a softplus margin. The paired control exchanged which nodes were compared. It did not remove all auxiliary computation.

Seed 449 reached **728 correct versus 726**; seed 457 scored **730 versus 730**. The mean change was **+0.11 pp** and the descriptive interval crossed zero. A post hoc check on the training triples found that the starting model already found genuine associations easier and all continuations fit the genuine relation somewhat better. Improvement at the task directly used in training is not proof of compositional generalization. The later clause study produced an even clearer version of that distinction.

**Evidence:** [configs/research-composition-triples-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-composition-triples-v1.json), `composition_data.py`, `composition_triples.py`, `composition_probe.py`; PR22 `258e6c557e92dc7ed765a2070482914de6c11ee3`.

### 15.2 Gold versus teacher phrase targets, 02:32–02:46 UTC · PR23

This was not another comparison of unlabeled snippets. It used phrases with human tree grades. A review of the initial cohort found possible repetition of replay roots and ambiguity checks limited to selected trees. The revised selection excluded **130 replay-root overlaps and 977 neutral or conflicting groups**, retaining **603 negative and 603 positive phrases**. These counts describe that selection process, not a statement that every occurrence in every eligible tree had been exhaustively screened. The later coverage correction makes this qualification important.

Only 14 of the 1,206 selected phrases had a teacher sign different from the human polarity. The experiment thus changed confidence as well as the labels on a small minority. Gold was represented as a fixed margin of magnitude 5 and compared to clipped teacher margins at temperature 2.5, with phrase weight 0.40. Both graphs were computed, holding input order, anchor and optimization fixed. Each batch included up to 32 phrase items and 48 roots; one pass took 38 updates. A mistyped 62-character metadata digest was caught before fitting and corrected. It was a guard defect, not a bad result discarded after scoring.

At seed 461 gold scored **732 vs 730**. At 467 it scored **727 vs 731**. Mean gold minus teacher was **−0.11 pp**. On the 14 training disagreements the gold-trained arms matched the gold answer on eight and nine items, compared with six and five for the teacher arms. The treatment could change training fit while failing to demonstrate a net gain on the familiar dev split. The archived evidence covered 12 optimizer checkpoints across four arms.

**Evidence:** [configs/research-phrase-target-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-phrase-target-v1.json), `phrase_target_data.py`, `phrase_target_train.py`, `phrase_target_probe.py`; PR23 `fb4e39632403f4f483fc4188856e30cc11e71e50`.

### 15.3 An ensemble of targets, not an inference ensemble, 02:47–02:59 UTC · PR24

Four frozen sources supplied training distributions: DistilBERT, seed 201, the v0.5.0 incumbent, and the separate pretext-derived student. Their scalar margins were clipped to ±5, divided by 2.5 and passed through the logistic transform. The four resulting probabilities were averaged equally. The implementation reconstructed a two-logit representation and checked that its temperature-adjusted probability reproduced that mean. Averaging these probabilities is not equivalent to averaging raw logits with unbounded scales.

The mixture changed the original teacher’s top class on only **six** of the same 1,206 phrases. The sources were highly related, so four sources did not constitute four independent sets of human judgments. Two fresh students were compared with the already trained single-teacher controls after verifying the two batch plans. At 461 the counts were **727 vs 730**, and at 467 **726 vs 731**. The mean was **−0.46 pp**. The historical descriptive interval was reported below zero, but the experiment was adaptive and still used the same 872 rows. There was no reason to relabel this a universal result against ensembles.

**Evidence:** `ensemble_phrase_cache.py`, `ensemble_phrase_train.py`, `ensemble-preflight.zip`, `sst-ensemble-targets-source-report.zip`; PR24 `e5f26b0c51f32d56197a3a3c146a69f2bd563463`.

## 16. Broader phrase coverage: three protocols, only one fit

**03:02–03:23 UTC · PR25.** If most target manipulations merely refined the confidence of an already correct teacher, perhaps a more useful change was to spread phrase supervision across source roots. But a matched comparison required both a broader source set and exact demand for particular polarity and WordPiece length combinations. These conditions were not interchangeable.

### 16.1 Why a plausible plan failed

The original flow problem required 1,206 slots under fixed candidate representative rules and root constraints. The maximum flow filled **1,205**. A positive length-61 slot remained unsupported. A simple count for each length and label could be adequate while the joint assignment still failed because two possible slots competed for the same witness. The negative result is about the fixed representative and flow rules. It is not a mathematical impossibility theorem for every conceivable phrase selection.

A separate amendment allowed a two-slot length exchange conditional on preserving the padded shapes of every combined phrase-and-root minibatch, in both seed plans. This was more stringent than comparing only the maximum phrase length in isolation. All **five** eligible exchanges failed to supply a length-61 phrase under the proposed design. No training result from that amendment exists.

A third design removed the unsupported slot **from both populations**. It retained the old-cohort exclusions and required broad matches at every remaining polarity and untruncated length, with a distinct eligible witness for every broad item. This design was feasible. Four fresh matched 1,205-phrase arms were run; the old 1,206-phrase controls were not silently trimmed after training. Each plan used 38 updates. The per-batch length vectors matched, not just a global histogram.

### 16.2 Measured result and the correction that must accompany it

| Continuation seed | Old source | Broader source | Net change on 872 dev rows |
|---|---:|---:|---:|
| 461 | 731 | 733 | +2 |
| 467 | 730 | 731 | +1 |

The paired mean was **+0.17 pp [−0.34, +0.69]**. The initial account needs four qualifications:

- Root alignment was by **canonicalized text plus grade**, not exact raw strings. Case and formatting differences were real and should not be erased by the word “exact.”
- Disjoint selected keys and designated witness-root identifiers did **not** mean disjoint tree contents. Fifty-one broad selected keys occurred in 72 old-source trees.
- Twenty-seven of the 1,205 old keys had a neutral occurrence elsewhere in eligible training trees, compared with zero broad keys. This is differential screening, not proof that 27 labels were wrong, and not proof that the asymmetry caused the small positive difference.
- The local lock was assembled after the relevant cache existed. A later reconstruction matched cohort and teacher-cache contents. Content identity supports consistency but cannot retroactively certify the order of all historical events, the solver choice or independent preregistration.

The early feasibility check preceded training; another review checked completed arms before freeze. The full overlap and reconstruction checks were post-run. The combined **final corrections** archive includes the earlier label-only supplement and supersedes it for interpretation. The original measurements and historical artifacts remain intact.

**Evidence:** `phrase_coverage_data.py`, `phrase_coverage_amended.py`, `phrase_coverage_reduced.py`, `phrase_coverage_cache.py`, `phrase_coverage_train.py`, `sst-phrase-coverage-final-corrections.zip`; PR25 `122ba7ccb8c4cc6204110847d99f65b92029338f`.

## 17. Symmetric screening, a training-only diagnostic and averaging

### 17.1 A more symmetric source comparison, 03:25–03:42 UTC · PR26

The revised design applied the same grade screen to both sources and excluded cross-tree exact-key appearances in both directions. It produced **756 matched pairs**, each condition containing 378 negative and 378 positive examples and 756 distinct witnesses. Untruncated lengths including special positions ranged from 3 to 56. There was no witness-root overlap between the selected conditions. The independent reconstruction reported that 6,039 of the 6,047 historically allowed binary roots passed the additional eligibility screen.

The root audit compared the canonical training text/grade multiset in all 8,544 trees. No selected old key appeared in the 1,205 original broad witness trees; no selected broad key appeared in the 861 original old source trees. Counts 127 and 51 in the selection material described candidate overlap *before* final exclusions, not selected violations. Exact-key and grade matching did not make related words, semantic content, editorial sources or upstream teacher exposures independent.

Broad versus old produced **730 vs 734** at 461 and **735 vs 734** at 467. The mean difference reversed to **−0.17 pp [−0.75, +0.34]**. This did not establish a negative causal effect of broad coverage. Symmetric selection also changed the size and content of both cohorts. It removed two specific asymmetries without creating an isolated estimate of every way diversity matters.

**Timing erratum:** the design was published before generation of the final subset. The ordering of a parallel aggregate feasibility scan relative to publication was not established. **Metadata erratum:** five metadata files were not individually listed and enforced by the original public input manifest. Later hashes matched nested predecessor commitments and the fit lock. This is useful evidence, not retroactive direct enforcement. The combined correction contains the timing erratum and two later regression tests. The earlier clean-overlay count of 136 and later count of 138 refer to different test inventories, not different training outcomes.

### 17.2 Fit on the source cohorts, 03:44 UTC

A post hoc training diagnostic found seed 201 already correct on **745 of 756 old phrases** and **742 of 756 broad phrases**. Continuations tended to improve fit on their own source. These were human-labeled training phrases, not 1,512 fresh examples. The diagnostic helps explain why a small intervention can move little at the sentence level. It cannot establish the limit of a different model, a different distribution, or a genuine held-out task.

### 17.3 Averaging within trajectories, 03:46–03:58 UTC · PR27

The averaging study combined weights from steps 16 and 24 at equal weights on each of four existing symmetric-screen trajectories. The comparison was with the trajectory’s own final checkpoint. It had no additional optimizer updates and no inference-time averaging of multiple networks. The construction was prospective with respect to evaluation of the new averages, but its motivation was post hoc given the earlier trajectories.

| Average | Its final-checkpoint control | Net correct |
|---:|---:|---:|
| 730 | 734 | −4 |
| 730 | 730 | 0 |
| 734 | 734 | 0 |
| 734 | 735 | −1 |

The mean was **−0.14 pp**. The unchanged terminal weights remained preferable to pursuing this particular averaging rule. The original optimizer states belonged to the source trajectories. An average of two model states did not have a corresponding trained optimizer state.

An exact-inventory replay guard then rejected a repository layout containing four additional mixture-study files. That was a provenance mismatch, not evidence that the averaged model had to be retrained. An isolated copy derived from the protocol restored the required layout. Two initial test failures there came from a missing unrelated fixture. Restoring that fixture produced 142 passing tests in the isolated layout; the full overlay separately passed 146. Do not collapse these into 288 tests or treat the full overlay as byte-identical to the isolated layout.

**Evidence:** `phrase_symmetric_data.py`, `phrase_symmetric_train.py`, `scripts/build_symmetric_precommit.py`, [docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md), `SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md`, `SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md`, `checkpoint_average.py`, `sst-checkpoint-average-provenance-erratum.zip`. PR26 `5f2e01335e2dd8de38516bb241c63e19dee32cd4`; PR27 `8300039993b851443c2954937e7c1fd6b98653f7`.

## 18. A larger root pass and a change of research coordinator

**04:02–05:23 UTC.** A proposal to constrain movement away from seed 201 began as a small 24-update L2-SP intervention. The draft accumulated guard reviews before training: validating the anchor and inputs before writes, rejecting unsafe paths, binding the frozen models to their actual weights, checking the full history of optimizer state rather than just its filename, and distinguishing a failed reservation from unused time. The draft was preserved. It did **not** become the measured treatment. The program was enlarged before fitting to cover all 6,047 authorized roots in each arm.

The new design used two phrase cohorts, two continuation seeds and two penalty settings. All eight began from the same trained seed-201 model. For each source/seed, a sham had the same plan and penalty computation with zero multiplier. Its paired treatment paid a quadratic cost for moving away from seed 201. AdamW decay pulls toward zero; this penalty pulls toward a specific prior solution. It is therefore meaningful to use both and compare a zero-weight branch, rather than call any small-weight model a successful preservation intervention.

By 04:38 the eight-arm study was under way. A 04:49 checkpoint reported seven of eight arms, with the last broad treatment in progress. At 04:50 all eight had 126 committed updates and no dev scoring had occurred. A later freeze and archive preserved 24 optimizer snapshots. The unscored handoff is a real historical state, superseded by the next section’s readout. It should not be conflated with the **final** 30-model panel, which remained unscored permanently at the project cutoff.

The handoff crossed a model-setting boundary. The Terra conversation and a changed saved default did not necessarily agree. A draft for extra-high effort was not itself an applied setting. The succeeding Astra research thread began at 05:23:55 UTC and subsequently reported `GPT-6.3 Astra`, extra-high effort and fast speed in both records. This is a coordinator identity and cost boundary only. The scientific execution base stayed at the PR27 source commit, with subsequent studies layered around its 73 pinned Python modules. Later Git merges were not silently substituted into already locked computations.

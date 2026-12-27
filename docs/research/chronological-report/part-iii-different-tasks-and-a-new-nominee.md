[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-iii-different-tasks-and-a-new-nominee"></a>

# Part III. Different tasks and a new nominee

## 8. A favorable number on a different problem

**26 Dec · 22:58–23:23 UTC · v0.6.0 / PR12.** At this point a project summary that merely listed “best accuracy” would become actively misleading. The project began comparing complete IMDb reviews, original SST movie sentences, and a UCI Yelp sentence subset. Domain and input length vary independently. Even when all three records have two labels, the examples and the estimand are different.

### 8.1 The IMDb classical path

The IMDb development protocol grouped exact reviews before splitting the official training population. A deterministic salt and 1,250 of 10,000 hash buckets allocated the development fraction. The goal was to avoid giving exactly repeated text separate chances to enter model fitting and selection. It did not guarantee that two reviews about the same film or by the same author could never be correlated. The design separated word and character representations: up to 180,000 word features and 140,000 character features. The word alternatives included TF-IDF, a class-conditional log-count-ratio transform, and a negation-aware variant. Character word-boundary n-grams covered lengths three through five. The grid allowed character scales of 0, 0.35 and 0.65 and regularization settings C = 2 or 8.

The ratio transform asks how much more typical a feature is under one class than the other, with smoothing to avoid infinities. A discriminatively trained classifier can then use a representation already oriented by training-label frequencies. Negation marking can preserve a local distinction that a bare list of words would lose. These mechanisms differ from a language model pretrained on an external corpus. They were fitted to movie-review labels. By 23:04 the first reported classical development leader achieved **93.00%**. This was a development observation, not the value subsequently reported on 25,000 official test reviews.

### 8.2 Sparse neural and local-sequence challengers

The neural study compared a sparse lexical network with a hybrid that also processed a bounded sequence. The recorded design used 80,000 lexical features, 24,000 token entries, a sequence limit of 320, channel dimension 48, lexical dimension 24, dropout 0.22, batch 128 and a five-epoch plan. The fixed neural seed was 20261226. Those settings should not be attributed to the SST WordPiece student. In particular, the final nominated neural IMDb model was **sparse**, not the hybrid and not a Transformer.

Two follow-ups tested plausible ways of extracting more information from the same domain:

1. **Unlabeled pseudo-labels versus replay.** A selected word-only classifier supplied pseudo-labels above a fixed absolute-margin threshold of 1.35. The design bounded the per-class count, weighted pseudo-items at 0.4, and compared them with extra training replay. The reported pseudo-label arm did not beat its replay control. The candidate did not become the test winner. The repository result ledger reports 92.93% dev for both train replay and unlabeled pseudo-labels. The supplementary tables below retain the other reported candidate measurements; no missing endpoint is inferred.
2. **Out-of-fold lexical supervision.** Three internal folds produced lexical scores for examples excluded from the corresponding teacher fit. The student received temperature-2 targets, a 0.55 distillation coefficient and clipped margins. A matched reduced-LR control was necessary because changing the training schedule alone could change convergence. At 23:10 the reported validation scores were 92.22% with cross-fitting and 92.06% for the reduced-rate control. The small dev difference did not beat the 93.00% classical development leader. This is an early example of a method that later reappeared in a more controlled form on SST.

An accuracy-first validation rule, then validation loss and candidate name, chose the official-test representatives. The plan allowed a labeled blend only if it met its stated gate. The two measured headline results were **standalone**.

| Frozen IMDb model | Correct / 25,000 | Accuracy | Population |
|---|---:|---:|---|
| Classical | 22,993 | **91.97%** | Complete reviews |
| Random-init sparse neural | 22,941 | 91.76% | Complete reviews |

The 52-decision gap was about 0.21 pp. The reported paired group-bootstrap 95% interval for **neural minus classical** was **−0.43 to +0.01 pp**. That does not establish a sharp advantage at every plausible population value. A 91.97% result is genuine for this recorded IMDb comparison. It does not transfer to an 872-row SST dev set or establish that a small attention encoder reached 90% on sentences.

**Source trail:** [configs/research-imdb-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-imdb-v1.json), `research-imdb-neural-v1.json`, `research-imdb-pseudo-v1.json`, `research-imdb-oof-v1.json`, `research-imdb-eval-v1.json`; [src/cpu_sentiment/research_imdb.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/research_imdb.py), `research_hybrid.py`, `research_pseudo.py`, `research_neural_oof.py`, `research_evaluate.py`. The configuration records a full-test primary result and narrower descriptive overlap checks, not an invitation to select a nicer subset after inspection.

## 9. SST ordinal information, surface invariance and a Yelp check

The SST side of the same research cycle started from the v0.5.0 line. The basic problem was that a binary task discards the neutral grade and the distinction between mildly and strongly positive or negative ratings. A training-only ordinal head used ordered thresholds constructed with positive increments. This makes crossing a more positive threshold structurally harder than crossing a lower one. The ordinal signal could constrain the representation without adding a third output class at deployment.

The recorded ordinal family comprised binary replay, replay with an anchor, ordinal supervision on polar examples, and ordinal supervision including neutral examples. Anchor weight was 0.30 at temperature 2; the ordinal objective had weight 0.45. Four epochs, seed 31415, batch 96 and LR 0.00015 were specified. The companion surface study compared a two-view dropout control with paired detokenization. It averaged CE on both views and added a symmetric KL consistency term at weight 0.3. It used three epochs and seed 18439. The intervention tested whether knowing that two renderings should agree improved the model beyond merely seeing stochastic copies. A control with one forward pass would have mixed this question with the effect of extra computation.

There was a concrete operational failure: the two SST workers and an overlapping offline test exceeded available memory. Completed arms and saved batch checkpoints survived. The remaining work was resumed sequentially and test execution moved after training. These early interruptions are not interchangeable with the later six-block out-of-memory events. Different runtime windows and accounting methods preclude adding every failure note to a single counter.

The strongest new SST-dev endpoint in this cycle scored 713/872, **81.77%**, against the incumbent’s 712/872, **81.65%**. The retained summary supports that winning result; it does not support assigning 81.77% to every ordinal or surface arm. The one-decision difference was used to nominate a challenger **before** looking at Yelp, not to retire the incumbent.

The separate UCI Sentiment Labelled Sentences Yelp subset had 1,000 examples, 500 per class. Here the incumbent achieved **82.6%** and the challenger **81.3%**. A one-decision development lead on movie text became 13 fewer correct restaurant sentences. This was evidence against a broad product upgrade, not an estimate of the challenger’s original SST-test accuracy. No Yelp-based retuning or renewed original SST test was reported. The comparison illustrates the difference between evaluating a prechosen candidate on another domain and designing a model to maximize that domain’s answer key.

**Records:** [configs/research-sst-ordinal-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-sst-ordinal-v1.json), [configs/research-sst-surface-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-sst-surface-v1.json), [configs/research-yelp-eval-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-yelp-eval-v1.json); `research_ordinal.py`, `research_surface.py`, `research_yelp.py` under `src/cpu_sentiment/`; [v0.6.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.6.0). The retained integration note identifies PR12 at `902282f9f1fa9fbfcf6eca25c97c7629fb1bd4c1`.

## 10. Teacher diversity, confidence selection and pretraining

### 10.1 A teacher gate that declined to train a student

**26 Dec · approximately 23:23 UTC.** The secondary teacher pilot used `tabularisai/multilingual-sentiment-analysis`, revision `8cb26faf1e45e13321dfaab04c4a5de4e26b2c42`. A plausible argument was that two teachers make different mistakes, so a mixture might help. The protocol required minimum alternate accuracy, a minimum count of unique corrections and an improvement of at least three dev examples for a fixed mixture. Fractions 0.15, 0.30 and 0.50 were considered. The alternate model uniquely corrected **41** development examples but the best fixed mixture did not improve on the existing teacher. The training gate failed. There is no completed alternate-teacher student to count here.

An oracle allowed to choose the correct teacher after seeing each answer can exploit complementary errors. A fixed mixture chosen without those answers may instead weaken a strong margin on the more numerous examples the incumbent already gets right. The project repeatedly encountered this difference between *available information* and *a decision rule that can use it*.

### 10.2 High-confidence selection, not disagreement mining

**26 Dec · result reported 23:30 UTC · PR13.** The project reconstructed the 22,000-snippet teacher cache. A fixed sample fraction was applied within predicted-polarity and WordPiece-length strata. The two arms selected 13,197 snippets each, not an unstratified 13,200. One favored high margins; the other sampled randomly with the same per-stratum count. Transfer and root phases each lasted two configured epochs, with larger feature weight during transfer than during root consolidation. Both arms used the inherited pretrained teacher; selecting high-confidence examples did not make the labels human judgments.

| Reused SST dev comparison | Outcome |
|---|---:|
| Stratified random | 81.08% |
| High teacher margin | 82.22%, 717/872 |
| Net high-margin gain over matched control | +10 sentences |
| Net high-margin gain over the v0.5.0 incumbent | +5 sentences |
| Reported paired descriptive interval against matched random | −0.23 to +2.64 pp |

The two comparisons use different baselines. The five-decision gain is not a second replication of the ten-decision result. The high-margin checkpoint became a useful *research starting point* while the incumbent remained recommended. The later negative result on student disagreement did not directly refute this experiment; it used a different selection question and different matching strata.

### 10.3 Unlabeled replacement detection

**26 Dec · reported 23:49 UTC · PR14.** A new width-192, three-layer student was trained with or without a preliminary replacement-detection task. The plan specified 36,000 pretext rows, 1,024 pretext validation rows, two epochs, batch 128, 18% replacement rate, 16 replacement candidates and seed 51591. The downstream design specified four expanded and three root epochs. Both arms received the same student architecture, supervised downstream batches, teacher cache and update schedule. The pretext arm had extra unlabeled data and compute, so this was not a fixed-total-FLOPs comparison.

Both arms reached **79.36%** on reused SST dev. The equality is a result for this pretext recipe, not proof that language pretraining is useless. A critical subsequent correction: the archived alternate-lineage checkpoint later used for transfer was a **supervised, train-internal-selected expanded epoch-3 model** with prior IMDb pretraining and cached DistilBERT supervision. It was not a pristine language-only checkpoint. The historical filename and the actual selected training stage must be distinguished.

### 10.4 First gold tree relation

Two independent train-tree mirrors were pinned in [configs/research-sst-tree-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-sst-tree-v1.json). Their roots were aligned to all 8,544 training rows by normalized text and grade, allowing order differences. The audit found **2,216** eligible parent–child polarity reversals. A context can reverse a phrase’s sentiment, so a natural question was whether the actual relation carried more value than simply showing the model both labeled phrases.

The paired comparison matched human-labeled items, initial checkpoint, root replay and update budget. It permuted the child associations inside same-label groups for the ranking term only. The genuine arm therefore could not claim credit merely for the labels shared by both arms. The plan used 48 pairs and 48 replay roots per batch, seed 70151, a 0.5 ranking margin, ranking weight 0.35 and pair CE weight 0.55. The true relation achieved **81.54%** against **81.19%** shuffled, three extra dev decisions. This small exploratory result motivated stronger tests without changing deployment.

**Records:** `configs/research-sst-{teacher-pilot,confidence,pretext,tree,tree-pair}-v1.json`; `research_teacher_pilot.py`, `research_confidence.py`, `research_pretext.py`, `research_tree_audit.py`, `research_tree_pair.py`. PR13 merge reported at `76de68dad62fada3018a7b392773b9955956966c`; PR14 at `70796ddab652b19654f06e84d6118f91a12c8cd3`. The 60-test integration report is evidence of software checks, not additional examples classified correctly.

## 11. A fixed research candidate emerges

**26 Dec 23:58 through 27 Dec 00:43 UTC · PR15.** These studies ran while model-routing changes were being discussed. A saved default and the active conversation selection were not interchangeable. The early studies were still recorded in the low-cost Sol conversation, not automatically the later Terra session. The scientific comparisons concern the programs below, not the chat model that coordinated them.

### 11.1 Local order and equal-word diagnostics

A position-aware Transformer can represent order, yet may learn a decision rule close to a weighted bag of words. A small adapter tested whether giving it an explicit local directional contrast helped. A symmetric counterpart controlled for the presence and parameter count of the adapter; replay controlled for training without it. Both adapters sat on a Transformer that already had position vectors. “Symmetric” therefore does not mean a globally order-invariant network.

The adapter combined a masked center with neighbors one and two positions away. It compared a signed left-minus-right contrast with its absolute magnitude while preserving the sum features. The local-order protocol used seeds 117, 129 and 143, two epochs, a width-64 adapter, base LR 0.00005 and adapter LR 0.00025. It mixed pair and root supervision and an anchor. The mean dev results were **83.14% symmetric, 82.61% signed and 82.84% replay**. The signed-minus-symmetric contrast was **−0.54 pp [−1.22, +0.12]**. The internally nominated replay seed 129 reached 82.80%. The best observed symmetric arm reached 83.37%; it was not the nominee.

In a synthetic scope probe, the starting model and the nominated replay model each got both members right on just **8 of 96** same-word-multiset pairs. The success criterion required both complete decisions, not a count over 192 independent items. Training data contained no conflicting-root group under the identical-token-multiset check and only two conflicting expanded-phrase groups in the reported screen. That scarcity helps explain why ordinary classification loss may not strongly demand a directional distinction. It does not turn the synthetic labels into an independently annotated film benchmark.

### 11.2 A weight path that went nowhere

The interpolation study examined coefficients 0, 0.25, 0.50, 0.75 and 1 on the confidence endpoint along a same-architecture parameter path. Selection used the historical internal accuracy, then CE, then a lower interpolation coefficient. It chose the unchanged incumbent. No new gradient optimization occurred. This is a useful negative result precisely because it prevented picking a deployment blend from a fresh dev sweep. It is not the later averaging of neighboring updates within a single trajectory.

### 11.3 When hard examples were worse

Within high-confidence teacher strata, the project compared stratified-random auxiliary examples with examples on which the current student disagreed. The minimum teacher margin was 4, with further margin cuts at 6 and 8 and length cuts at 16 and 32. The matching controlled several obvious sources of imbalance. Both arms received **4,241** auxiliary snippets. The hard arm contained 2,122 sign disagreements, versus 586 in the random arm. It was demonstrably a different training distribution. The comparison used seeds 201 and 203, 56 auxiliary examples and 40 roots per step, two epochs and LR 0.000065. A NumPy-to-JSON audit serialization error was corrected before any optimizer step; no arm had to be rerun for that error.

| Condition | Reused dev result | Interpretation |
|---|---:|---|
| Prior high-confidence starting student | 717/872 = 82.22% | Historical reference |
| Stratified-random mean | **83.77%** | Better of the two sampling policies |
| Student-disagreement mean | 81.59% | **−2.18 pp** relative to random |
| Random seed 201 | 729/872 = 83.60% | Selected on train-internal criteria before that dev readout |
| Random seed 203 | 732/872 = 83.94% | Higher observed dev score, not the nominee |

The words “random seed 201” refer to **both** the random-sampling arm and a training-order seed. They do not mean that this checkpoint had never received pretrained supervision or that it was constructed from newly random weights for every continuation. It inherited the earlier representation-trained model. It was the prospective independent-evaluation candidate, not a replacement for v0.5.0. An internal nomination can reduce one form of cherry-picking without creating an independent evaluation.

### 11.4 Human-edited counterfactuals

The training-only counterfactually augmented IMDb resource contained human edits at document level. Extracting sentence pairs did not automatically transfer human sentence labels. The selection required text length and similarity constraints, exclusion checks and a local teacher gate. **266** pairs survived. The actual relation was compared with stratum-shuffled partners using the same sentences and weak labels. The intervention was which pairs supplied the ranking term. Seeds 31 and 47, 24 pairs per batch, 64 roots and five configured epochs limited the comparison.

Both conditions averaged **83.26%** on reused SST dev. A small apparent improvement on a negation slice had an interval spanning zero. This did not show that human edits have no value. It showed no clear advantage of the authentic pair relation over this specific conditional shuffle once the same material was available to both arms.

**Records:** `configs/research-sst-{local-order,weight-path,hardteach,cad}-v1.json`, [src/cpu_sentiment/local_order_model.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/local_order_model.py), `research_scope_probe.py`, `research_order_collisions.py`, `research_weight_path.py`, `research_hardteach.py`, `research_cad_extract.py`, `research_cad.py`, [reports/hardteach/report.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/hardteach/report.json). PR15: `8319200a640e86ea1cffd9a2104bbc04c539e96b`.

## 12. Same snippets, different targets; the independent benchmark problem

**27 Dec · reported 00:46 UTC.** Another comparison held the selected 4,241 snippets, gold training examples and training budget fixed. For one condition the auxiliary targets came from a frozen starting student. For the other they came from the original pretrained DistilBERT teacher. This was not another disagreement-mining experiment. It changed who supplied the target while holding the inputs fixed.

Frozen-student targets averaged 83.37% on dev; teacher targets averaged 83.94%. The reported difference was **+0.57 pp [−0.46, +1.61]**. The best teacher-replay seed reached 734/872, or 84.17%. The checkpoint nominated before dev was scored reached **83.37%**. The favorable maximum therefore did not establish that the research candidate should change. This distinction persisted through all subsequent work.

In parallel the project looked for a clean answer to a different question: can the candidate classify *new standalone written movie-review sentences*? Simply finding another file with binary labels was not sufficient. MOBO had sentence judgments but drew from Stanford IMDb, a source already used in training or selection. CMU-MOSI offered a different population but raters judged audiovisual opinion clips. Sentiment expressed in a clip is not necessarily recoverable from its written transcript in isolation. Article-level review scores, star labels and teacher votes likewise cannot be promoted to direct sentence annotations.

The project identified rights-cleared leads including individual *Journal of Religion & Film* articles. A later protocol supplied seven item-level leads from six publishers. The blind-pilot audit separately documented nine articles across two publishers, eight from one journal. These were different snapshots and scopes, not sixteen confirmed disjoint sources or a representative random sample. The materials were **unlabeled at the needed unit**. No real human votes were collected. No new independently validated score exists for seed 201.

The later kit kept model predictions out of annotator packets, bound the candidate and comparator before ballots would be opened, and specified three independent judgments per sentence. A pilot could report usability, annotation coverage and agreement. It could not certify model performance merely because model-loading smoke checks or synthetic ballots worked. An abstention, neutral or ambiguous decision must be handled consistently under a fixed protocol rather than dropped after inspecting which model benefits. This amounted to evaluation engineering, not a successful evaluation. The recorded additive blind-pilot overlay passed 151 tests at its point in the history.

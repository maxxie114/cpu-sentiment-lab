# What the student learned

**A chronological research history of `sentiment-transformer-experiment`**

**Max Xie’s CPU sentiment project · 26–27 December 2026 · Through the archival handoff and release `archive-2026-12-27`**

Technical retrospective for repository review. All measurements below are historical. Compiling this document involved reading existing reports and records, not training a model, loading a dataset, running inference, calculating another evaluation, or completing the cancelled study.

**The result in one sentence.** The project obtained a fully supervised scratch Transformer above 80% on a previously used binary SST test, a standalone student with pretrained-teacher supervision at 82.76% on that test, and evidence that lexical supervision could improve a separate compact Transformer inside training folds. It did **not** demonstrate independent 90% SST accuracy. The last 30 trained students have **no evaluation result**.

## Publisher’s verification and reading guide

This edition combines Hyperagent’s detailed retrospective with a **74-milestone Git timeline**, additional original result/configuration tables and a machine-readable source register. The scientific evidence cutoff is commit `ebf62d67ba1bbbdd0b63fb111078308b07d82064` (PR78). Main-narrative timestamps are attributed to Hyperagent’s retained activity records; the appendix uses independently read Git integration timestamps in **PST (UTC−08:00)**. These are different clocks and events, not interchangeable start times.

The primary report is one Markdown file. A [chapter index](CHRONOLOGICAL_RESEARCH_INDEX.md) provides smaller reading files. The [source manifest](chronological-report/SOURCE_MANIFEST.json) records the exact revision, document hashes, first integration and last modification for 180 historical Markdown records. Source tables are copied without recalculating model outcomes. Original reports and their corrections remain unchanged.

**Current status:** research stopped; v0.5.0 remains the recommended SST checkpoint; the final 30 models were trained and archived but never scored. Historical “next step,” “do not launch,” or “not yet evaluated” statements describe their original stage and do not authorize a new run. The old 90% release gate was superseded only for archival publication of already existing weights, not for performance claims.

**Verification limits:** this is an editorial and artifact review, not reproduction of training or a new dataset evaluation. Historical activity times and account snapshots not present in Git are explicitly attributed to the retained retrospective; they are not independently verified billing. No dollars are assigned to individual runs without a supporting ledger. The supplied owner screenshot and the later account snapshot are different observations. All percentages retain their dataset, denominator and selection status.

### How to navigate the record

| Part | Question | Principal evidence |
|---|---|---|
| [I. The benchmark](#part-i-the-benchmark) | What was predicted? What was held out? | Original splits, model cards, v0.1.0 |
| [II. Changing the learning signal](#part-ii-changing-the-learning-signal) | Did reward refinement, phrase labels or distillation help? | v0.2.0–v0.5.0 |
| [III. Different tasks and a new nominee](#part-iii-different-tasks-and-a-new-nominee) | Where did the 91% figures come from? Why seed 201? | v0.6.0, PRs 12–16 |
| [IV. Matched continuations](#part-iv-matched-continuations) | Can another loss, tree relation or source improve an already trained student? | PRs 17–27 and the handoff to the full-root study |
| [V. Rebuilding the student](#part-v-rebuilding-the-student) | What actually transferred from the teacher? | Full-root study, replay, edits, confidence, depth and contextual targets |
| [VI. Lexical and compositional interventions](#part-vi-lexical-and-compositional-interventions) | Does changing the intended behavior help on natural sentences? | PRs 43–52 |
| [VII. Rethinking validation](#part-vii-rethinking-validation) | How much of apparent generalization depended on phrase exposure? | PRs 53–62 |
| [VIII. Teaching a compact model](#part-viii-teaching-a-compact-model) | Could a simple lexical classifier help a standalone Transformer? | PRs 63–71 |
| [IX. Dependence and the final design](#part-ix-dependence-and-the-final-design) | Would the advantage survive a stricter partition? | PRs 72–77 |
| [X. The last run and cancellation](#part-x-the-last-run-and-cancellation) | What completed, what stopped, and what was archived? | Real production receipts, PR78 handoff, weight archive |
| [XI. Conclusions and accountability](#part-xi-conclusions-and-accountability) | Which conclusions survive, and what did the work cost? | Decision record, corrections, limits, cost snapshots |
| [Evidence register](#evidence-register) | Where are the original records? | Repository paths, pull requests, dated records and release identifiers |

### Reading a number before comparing it

| Result | Population and denominator | Interpretation |
|---|---|---|
| 81.33% TF-IDF; 81.27% fine-tuned BERT; 78.64% scratch | Original binary SST test, 1,821 sentences | First project comparison of frozen representatives. The lexical and pretrained models differed by **one** sentence. |
| 80.29%, 1,462 correct | Same test, later supervised scratch student | A meaningful engineering milestone without pretrained weights or teacher labels. Not a fresh test. |
| 79.96% vs 80.29% | Same test, logit distillation vs matched CE | A dev gain did not carry to this comparison. |
| **82.76%, 1,507 correct** | Same test, v0.5.0 continuation | Retained SST deployment recommendation. Random student initialization, inherited tokenizer and pretrained-teacher supervision. |
| 92.26%, 1,680 correct | Same test, upstream SST-2 DistilBERT | Performance of the externally pretrained and task-fine-tuned teacher, not of a student. |
| 92.94% | Historical split *inside training* | Feature-student checkpoint selection signal. Wrong denominator for a benchmark claim. |
| 91.97% and 91.76% | Official IMDb test, 25,000 full reviews | Classical and sparse neural models respectively. Neither is the SST Transformer. |
| 82.6% vs 81.3% | UCI Yelp, 1,000 sentences | External restaurant-review check, incumbent vs new SST continuation. |
| 83.60%, 729/872 | Repeatedly used SST dev | Seed 201, nominated before that stage’s dev readout. No independent evaluation completed. |
| 84.40%, 736/872 | Same dev | Highest observed lexical-transport endpoint in the retained record. Secondary variant; not selected for deployment. |
| 90.90% vs 80.59% | Omitted training roots, 6,047 roots, two starts per condition | Deliberately different access to related labeled phrases. Not an SST test result. |
| 82.656% vs 81.619% | Later replication, 4,872 omitted training roots, two starts | A real within-design gain from lexical supervision over ordinary training. Not the final grouped run. |
| **No score** | Final grouped study, five blocks, two seeds, three treatments | 30 trained and exported endpoints. Neither a zero nor a result awaiting transcription. |

A difference of 0.1 percentage point on 872 rows is less than one whole decision for one model. Fractions of a decision appear when averaging matched starts. Conversely, a 10-point gap need not be an architecture improvement if the information available at training time has changed. These two observations explain much of the apparent contradiction in the project’s scores.

### Time, authorship and evidence convention

Times in this account are **UTC**, on 26 or 27 December 2026. Pacific time was UTC−8. Thus 05:23 UTC on the 27th was 21:23 on the 26th in California; the 18:25 UTC cancellation was 10:25 that morning. Minute-resolution headings generally mean *reported by that minute*, from an authored checkpoint or delivery note. They are not inferred Git timestamps or claims about the instant a tensor was written. Seconds in the final execution ledger come from actual stage records. A public protocol can precede fitting without constituting independent preregistration. A later report can describe an earlier run, and a higher-numbered PR can be acknowledged before a lower-numbered one.

The project began as **CPU Sentiment Lab** and continued under [maxxie114/sentiment-transformer-experiment](https://github.com/maxxie114/sentiment-transformer-experiment). Research and packaging work ran in the CPU environment; repository integration, CI review and publication were handled separately. Sol, Terra and Astra below identify the assistants coordinating different periods of the project, **not** the classifiers being compared. No orchestration model’s benchmark is a sentiment result.

The account combines a new chronology with edited technical sections from the project’s own retained public reports. Tables preserve the original comparisons, precision and measurement units. Where the original reports spoke prospectively, the surrounding chronology records what happened afterward. Human-readable package paths refer to the repository or the named archive, not a private machine. The final archive publication and PR78 status are attributed to the publisher’s handoff. The Hyperagent narrative was prepared from retained records; the publisher subsequently checked repository paths, headline results, source tables, the final archive and Git integration chronology against the pinned repository revision below. This documentation review did not rerun any experiment. No private transcript, temporary download capability, owner-only file identifier, individual prediction or SST text is needed to read this history.

<a id="part-i-the-benchmark"></a>

# Part I. The benchmark

## 1. From a portfolio classifier to a constrained research question

**26 Dec · first completed project report at 09:07 UTC.** The initial objective was practical: build a small classifier on CPUs, ship real weights, and let someone type a sentence into an offline command-line demo. An implementation that trained, froze, loaded and made the same decision outside its training directory mattered as much as the headline number. There was a 100-million-parameter ceiling, not a requirement to fill it. The protocol proposed a short measured budget and a throughput check before scaling. The first study’s measured fit and benchmark steps ultimately took 479.9 seconds on two CPU threads. That is not total project time, nor time spent pretraining Google’s model.

The scientific objective narrowed as work progressed. The central question became how well a **standalone Transformer whose parameters originate in a random initialization** could perform on the original binary Stanford Sentiment Treebank sentence problem. The aspirational goal was 100%; a defensible independent 90% result was the later performance standard for promoting new weights. The broad initial product comparison and the narrower research track should both be retained. A very good lexical model is useful even when it does not answer a Transformer question. The same is true of an upstream teacher.

The task is forced choice. A positive or negative output always exists, even if the input is neutral, factual, internally divided, or unrelated to film. The displayed winning softmax value was marked uncalibrated. One early synthetic demonstration produced a confident negative answer for an essentially neutral scheduling statement. This illustrates a property of the interface: the larger of two scores does not prove that either label belongs on the input. There was no abstention class, sentiment intensity output, conversational reasoning process or generative decoder in this application.

**Primary records:** `README.md`, [docs/experiment-protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/experiment-protocol.md), [reports/protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/protocol.md), [docs/DATA_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/DATA_CARD.md), [docs/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/MODEL_CARD.md), [reports/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md), [reports/experiments.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/experiments.json), [reports/metrics.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/metrics.json); [original release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.1.0).

## 2. Which Stanford task?

The Stanford Sentiment Treebank contains whole sentences and labels on constituent phrases. A full sentence is the root of a labeled tree. A non-root can be a word or span that also occurs inside a longer labeled example. The project’s headline task used **whole original sentences**, not a random split over phrases. Later experiments deliberately used additional training-only labels. That distinction was central to the research finding about overlap.

| Official membership | Five grades | Retained binary sentences | Neutral roots removed |
|---|---:|---:|---:|
| Training | 8,544 | 6,920 | 1,624 |
| Development | 1,101 | 872 | 229 |
| Test | 2,210 | 1,821 | 389 |

Grades 0 and 1 mapped to negative, grade 2 was excluded, and grades 3 and 4 mapped to positive. The code used upstream discrete grades. In terms of the documented scalar convention, negative covers [0, 0.4], neutral (0.4, 0.6], and positive (0.6, 1]. Treating 0.6 as positive would silently change the task. Neither the unlabeled GLUE SST-2 test nor a newly randomized validation split was the original test.

Stanford’s archive endpoints were unavailable to the original run. The project used the [Harvard NLP sentence mirror at `d61ded09`](https://github.com/harvardnlp/sent-conv-torch/tree/d61ded09c99c0199d8c5bca946cd65864de2b296/data). It pinned the six fine and binary train/dev/test files and checked agreement by normalized text and mapped label. The five-way files supplied sentence text and split-relative identifiers. This was a source substitution documented at acquisition, not proof that the unobserved Stanford ZIP was byte-identical. The mirror’s phrase-expanded train files did not enter the first run.

The audit normalized Unicode, case, whitespace and Penn Treebank parentheses. It found **two exact normalized train–test duplicate groups**. Official membership was preserved and the overlap disclosed. Removing examples after seeing answers would change the denominator and confound comparisons. The narrow audit could not rule out paraphrases, common review sources, related clauses, or upstream model exposure. The first test was held out within the project’s initial procedure; it was never an independently collected replication. Subsequent openings made it a **secondary benchmark** even when a later study froze its checkpoint before reading the labels.

The rights boundary is equally important. The repository’s source license does not automatically license the underlying review prose or all derived assets. The dataset card carried uncertainty about reuse rights. The project distributed code and aggregate results separately from raw review data. See the [original paper](https://aclanthology.org/D13-1170/) and [reports/sst-source.txt](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/sst-source.txt) for source context.

## 3. Three models, three information budgets

### 3.1 A lexical baseline with no contextual encoder

[src/cpu_sentiment/experiment.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/experiment.py) specifies a word unigram/bigram TF-IDF vectorizer, minimum document frequency 2, feature ceiling 40,000, sublinear term frequency and Unicode accent stripping. Only training text fits the vectorizer. Logistic regression used `liblinear`, C = 4, maximum 1,000 iterations, seed 17. The fitted binary coefficient vector plus intercept contained 18,372 parameters, not 40,000. Adjacent pairs can encode local polarity phrases even without attention. A small sparse model is therefore a meaningful control on short movie opinions, not a deliberately weak baseline.

### 3.2 The original scratch model

The scratch tokenizer used NFKC and case folding. It retained punctuation and within-word apostrophes, ordered training vocabulary entries by frequency with deterministic lexical tie-breaking, and reserved padding and unknown IDs. It did not use a pretrained text encoder. The baseline used learned token and position tables, input normalization and dropout, two width-128 pre-normalized Transformer encoder blocks with four heads, GELU and a feed-forward width twice the hidden dimension. A padding mask excluded padded keys; the pooled representation averaged valid contextual vectors. Layer normalization, dropout and a linear head produced two logits. The selected reference, `scratch-a-s17`, had 1,295,874 parameters.

Mean pooling is a reasonable CPU choice but gives a final representation where brief, decisive clauses must compete with many other positions. This is a possible source of difficulty, not a demonstrated causal defect. The project did not independently hold vocabulary, width, parameter count and data constant while testing every proposed explanation. [src/cpu_sentiment/model.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/model.py), `train.py` and `experiment.py` are more precise than informal later descriptions of the original architecture.

### 3.3 The pretrained classifier and a naming correction

The general-language checkpoint was [Google `bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2), pinned at revision `30b0a37ccaaa32f332884b96992754e246e48c5f`. The encoder and pooler were inherited, the binary head was newly initialized, and fine-tuning updated the network. It was not an already sentiment-fine-tuned checkpoint relabeled as the project’s own scratch result.

Some contemporaneous messages called this comparator **BERT-Mini**. Use the actual architecture ID and 4,386,178-parameter count. The project protocol and README also use **BERT-Tiny**. There is no evidence here of two different Google models receiving the same score. This distinction matters again when a separate, much larger and already SST-2-fine-tuned DistilBERT enters as a teacher.

### 3.4 Selection before the first test

The rule ranked eligible non-benchmark runs by best dev accuracy, then macro-F1, then run identifier, retaining the earliest exactly tied epoch within a run. It froze a representative from each Transformer family and the overall dev leader for the demo. The fixed baseline was reported alongside them. Only a small learning-rate/dropout search was attempted; extra seeds went to the favored recipe. These were not equally extensive hyperparameter searches, and the selected best run does not estimate a typical random seed.

| Model | Parameters | Dev | Test | Test macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF logistic | 18,372 | 80.28% | **81.33%** | 0.8132 |
| Scratch | 1,295,874 | 77.41% | 78.64% | 0.7863 |
| Google fine-tune | 4,386,178 | **81.65%** | 81.27% | 0.8125 |

The BERT model won the prespecified validation comparison. Logistic regression correctly answered one more test sentence. It would be misleading to choose the latter post hoc as if a 0.06-point rounded difference established superiority. The reported BERT Wilson 95% interval was 79.42%–83.00%. This describes sampling uncertainty for one model under a binomial approximation, not the uncertainty in a paired difference, model selection, or transfer to another domain.

Warm batch-one BERT latency including tokenization was 2.54 ms median and 4.88 ms p95 on the measured CPU. The source built into a wheel, the exported checkpoints loaded offline, and 10 original offline tests passed. These delivered the portfolio objective. They did not demonstrate a service-level latency guarantee or erase the substantial scratch gap.

<a id="part-ii-changing-the-learning-signal"></a>

# Part II. Changing the learning signal

## 4. Reward refinement: a binary contextual bandit

**26 Dec · reported 09:17 UTC · v0.2.0.** The first follow-up asked whether reinforcement-style refinement would improve the frozen scratch model. It did not generate reasoning traces, optimize language completions, query a reward model, or obtain new annotations. Each context was a labeled sentence, the action one of two labels, and the reward 1 for a correct training answer and 0 otherwise. The comparison that mattered was against continued cross-entropy on the same examples.

### 4.1 Why sample eight actions when there are two labels?

The experiment adapted group-relative policy optimization to the classifier’s categorical distribution. For each sentence it drew eight actions with replacement from a detached old policy. Their old log probabilities were stored. Within a sentence the advantage was `(reward − group mean) / (population SD + 1e−8)`. When every reward agreed, all advantages were set to exactly zero. Such groups stayed in the denominator and contributed to KL and any supervised term. Silently dropping them would make the effective step size depend on model confidence.

For an action, let `r` be the ratio of its new policy probability to its old probability. The clipped term minimized the negative mean of `min(r A, clip(r, 0.8, 1.2) A)`. The other terms were exact two-class KL from the current policy to the *original* frozen scratch distribution and, for the anchored arm, CE on the human label. The old policy changed across rollouts; the original did not. Conflating them changes what is being regularized. There was no entropy bonus. Scaling rewards from 0/1 to −1/+1 does not create a new source of supervision: centering removes the offset and standardization removes the scale except for the tiny numerical stabilizer. This was checked as a numerical property, not run as another learning arm.

A confident correct model often samples the same answer eight times. A confident **wrong** model can do so as well. In either case a group-relative policy-gradient contribution vanishes. Cross-entropy still knows which answer was desired. That mechanism helps explain why an RL objective derived solely from the existing label might do poorly in a low-action-count problem. It is a diagnosis of this formulation, not a general judgment on reinforcement learning.

### 4.2 What was matched

All four adaptive arms began from the same frozen 1,295,874-parameter scratch checkpoint and tokenizer. Seeds 17, 29 and 43 controlled order and the independent action streams, not three independent initial trained models. Every run traversed 6,920 distinct sentences in 173 minibatches of 40. Four minibatches usually formed a rollout; the last included five. Two optimizer passes over stored actions produced 346 updates and 13,840 optimizer example visits per arm and seed. No tail was discarded. Each policy run drew 55,360 labels and incurred old-policy and reference forwards beyond the CE computation. Equal updates did not mean equal compute.

The classifier used evaluation mode during policy optimization to disable dropout, while gradients were still enabled. The implementation disabled the attention fast path for consistency, clipped the gradient norm at 1 and guarded against nonfinite loss or gradients. It separately recorded ratios outside the clip interval and cases in which the clipped branch actually determined the loss. Zero-advantage samples make the difference between those statistics consequential.

| Method | LR | KL | CE coefficient | Fixed final mean dev | Best shared milestone |
|---|---:|---:|---:|---:|---:|
| Frozen reference | — | — | — | 77.41% | — |
| Continued CE | 0.00003 | — | 1 | **77.56%** | 77.56% at 346 |
| Pure GRPO-style | 0.00003 | 0.05 | 0 | 76.95% | 77.26% at 264 |
| Faster GRPO-style | 0.00010 | 0.10 | 0 | 77.37% | **77.68% at 264** |
| GRPO + CE | 0.00003 | 0.05 | 0.5 | 77.37% | 77.37% at 346 |

The faster arm changed both learning rate and KL pressure. Its advantage at the shared step 264 was 0.27 points over frozen scratch and CE at that step. Its dev-selected seed-29 checkpoint reached **679/872, 77.87%**, and reproduced the score after loading. Neither that best seed nor the earlier shared peak changes the fixed-budget winner: continued CE. In the faster arm **93.69% of sampled reward groups had no reward variance**. The anchor did not rescue terminal accuracy beyond CE. The 12 runs consumed 125.10 seconds of measured training-loop time. No SST test result was generated in this study.

**Record:** [configs/rft-prespecified.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/rft-prespecified.json), [src/cpu_sentiment/rft.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/rft.py), [src/cpu_sentiment/rft_objective.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/rft_objective.py), [docs/reward_design.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/reward_design.md), [reports/rft/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md) and [reports/rft/metrics.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/metrics.json). The published inference selection and the final-step scientific comparison answer different questions. The project later considered returning to reward optimization but did not establish evidence for repeating the same approach.

## 5. The first fully scratch result above 80%

**26 Dec · reported 19:22 UTC · v0.3.0.** Instead of paying for another transformation of the same label, the next program gave a smaller-width Transformer more genuine labeled training material. It preserved a strict no-pretrained-neural-supervision comparison. The existing bundles were used for compatibility checks, not as starting weights, teachers or sources of pseudo-labels.

### 5.1 Expanding the training side only

The original train split contained 6,920 binary sentences and 6,911 normalized distinct roots after the new preprocessing. The expanded arm combined them with the [StanfordNLP SST-2 train shard at `8d51e7e`](https://huggingface.co/datasets/stanfordnlp/sst2/tree/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb). Rows were grouped by normalized text. Contradictory groups were dropped, and original roots took precedence over duplicate same-label items. The resulting roster contained **67,079** supervised sentences and fragments. No global phrase table spanning evaluation splits was substituted. No exact normalized development-text overlap was reported. The shard did not provide the original parent-tree identities.

That last fact is easy to dismiss at this point in the story. It later becomes central. Exact string deduplication is useful, but if the test of interest is an internally withheld root, its long labeled subphrases can still be in the remaining fit. Conversely, an internal exposure effect is not proof of leakage into official SST dev or test. The project’s later experiments measured the first risk, not the second.

### 5.2 The revised network and optimization

The width decreased from 128 to 96, with two layers and four heads. Retaining a vocabulary ceiling of 12,000 instead of 8,000 at the reduced width kept the model near 1.31 million parameters. The historical train vocabulary contained 13,842 types. Each arm fit its own vocabulary from training data. The 48-token cap followed a training P99 of 47; 50 of the 6,920 original training rows and two of the 872 dev rows truncated. These were tokens from the project’s tokenizer, not the later WordPiece count.

The classifier concatenated masked mean and max pooling. A mean represents distributed evidence; a maximum can preserve a strong feature at one position. Embeddings and positions were initialized with standard deviations 0.04 and 0.012. The plan used AdamW, nominal LR 0.002, decay 0.04, batch 96, 0.20 dropout, 0.04 label smoothing, gradient clipping, 8% warmup and a cosine schedule. The expanded phase was followed by lower-rate full-sentence consolidation with a fresh optimizer. Both pre- and post-consolidation candidates could enter selection. The sentence-only plan allowed 14 epochs; the expanded schedule specified five expanded and four consolidation epochs. Settings describe the plan, not a claim that the final epoch won every run.

The sentence-only control was revealing. Its last online training accuracy reached **99.88%**, yet its best dev accuracy was **77.29%**. The online statistic includes dropout and changing weights; it is not an offline accuracy measurement at the final state. Even so, it makes a simple lack-of-fit explanation less persuasive. More capacity to memorize the same roots was not the only missing ingredient.

| Comparison | Dev | Later original test |
|---|---:|---:|
| Original scratch | 77.41% | 78.64%, original opening |
| Revised roots only, seed 17 | 77.29% | Not opened for this arm |
| Expanded seed 17 | 81.42% | 1,462/1,821 = 80.29% |
| Expanded seed 29 | 81.19% | Not a separate test nominee |
| Expanded seed 43 | 82.22% | Not a separate test nominee |
| Expanded mean, three seeds | 81.61%, sample SD 0.54 pp | No ensemble result |

The expanded recipe gained 4.13 points over the same-seed sentence-only control. It also changed the vocabulary contents, exposure count, optimization budget and schedule. It therefore supports the **recipe**, not a causal attribution of every point to extra labels. The selected median dev-ranked seed was 17, not the most favorable seed. On the previously used test it achieved macro-F1 of about 0.8028 and a reported Wilson interval of 78.40%–82.05% for accuracy. The point estimate cleared 80%; the interval did not establish a population lower bound above 80%.

**Record:** [configs/scratch-plus.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/scratch-plus.json), [src/cpu_sentiment/scratch_data.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/scratch_data.py), [src/cpu_sentiment/scratch_plus.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/scratch_plus.py), [docs/scratch-plus.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/scratch-plus.md), [reports/scratch-plus/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md). The per-seed CE values are also documented by the matched follow-up; the same-seed headline should not be substituted for the prespecified three-seed summary.

## 6. The first teacher–student experiment: output probabilities

**26 Dec · reported 20:49 UTC · v0.4.0.** A frozen [DistilBERT already fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13) supplied scores on the 67,079 audited training inputs. This is a more informative starting resource than a general language encoder plus a freshly initialized task classifier. The student, however, used its own scratch tokenizer and random weights. The key distinction is between inheriting **weights**, inheriting **supervision**, and depending on a teacher at **inference**. This student did the second but not the first or third.

### 6.1 The actual objective

For student logits `z`, teacher logits `u`, label `y` and temperature `T`, the objective was a weighted sum of smoothed CE and `T² × KL(softmax(u/T) || softmax(z/T))`. The teacher distribution was detached. With two classes the output target is effectively one probability: softer targets convey graded confidence but cannot transmit the full geometry of the teacher’s sequence features. This observation motivated the representation study; it is not proof of the mechanism behind this result.

The pilot grid contained `(α,T)` = (0.25,2), (0.5,2), (0.75,2), (0.5,4), (0.75,4). The selected recipe used α = 0.75, T = 4. The study cached train-only outputs with a 128-token teacher cap, batch 32 and 4,096-row chunks. A throughput and subset contingency existed, but the actual run used all audited rows. Ten planned attempts completed, with the selected recipe’s pilot contributing the first-seed evidence rather than making the pilot grid and replication two wholly independent tests.

| Family | Seed 17 dev | Seed 29 dev | Seed 43 dev | Mean dev | Frozen representative, secondary test |
|---|---:|---:|---:|---:|---:|
| Distilled | 82.91% | 82.22% | 81.31% | **82.15%** | 1,456/1,821 = 79.96% |
| Matched CE | 81.42% | 81.19% | 82.22% | 81.61% | **1,462/1,821 = 80.29%** |
| Frozen upstream teacher | — | — | — | 793/872 = 90.94% | 1,680/1,821 = 92.26% |

The student dev means improved by about 0.54 points. The **median-ranked representatives** were different seeds: 29 for KD and 17 for CE. The test difference was six fewer correct for KD, −0.33 pp, paired bootstrap 95% interval −1.87 to +1.21 pp. This is neither a demonstrated gain nor proof of material harm. It is a comparison of the frozen representatives selected under the rule, not a three-seed paired estimate on the test set. The test teacher led the distilled student by 12.30 points.

The measured budget was 23.82 minutes, including 356.6 seconds of teacher scoring before the test and 1,017.2 seconds of student update loops. These figures do not price upstream teacher training. The source and two student checkpoints were delivered with 33 offline tests. The earlier supervised scratch checkpoint remained preferable to this distilled experimental variant under the project’s reported decision.

**Record:** [configs/kd-prespecified.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/kd-prespecified.json), [src/cpu_sentiment/kd.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/kd.py), `kd_cache.py`, [docs/kd/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/PROTOCOL.md), [docs/kd/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/MODEL_CARD.md), [reports/kd/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md). The historical 80.29% and matched CE 80.29% are numerically the same; the matched arm is the relevant control.

## 7. Representation distillation and the durable v0.5.0 recommendation

**26 Dec · 20:57–22:15 UTC, with an interrupted replication.** The project changed the student, tokenization and training signals together. Claims about richer supervision must therefore use the **new matched CE and logit-only controls**, not the preceding 1.31M students. The original feasibility note described roughly 9.4M parameters; the final report described the standalone student as **9.61M**. The saved configuration and final count take precedence over a planning estimate.

### 7.1 A student that can receive token-level information

The model adopted the teacher’s 30,522-entry uncased WordPiece vocabulary, learned random token and position embeddings, three width-256 four-head Transformer layers, dropout 0.12 and max length 64. The classification head used the first token, a masked mean and a masked maximum. WordPiece allows aligned teacher/student positions. Segmentation is inherited, but knowing the integer for a piece does not initialize its semantics in the student embedding table.

Teacher outputs included two-class logits and projected hidden states from intermediate and final layers. The design used a 96-dimensional feature target and projection seed 75220. Student training heads mapped student states into that space. Each feature loss mixed the valid-token mean cosine distance at weight 0.65 with extra first-token distance at 0.35; the two layer objectives were averaged. The lexical objective separately aligned observed token types and a sample of 256 vocabulary IDs with projected teacher input embeddings; in the feature term its coefficient was 0.36. The first position already participates in the mean, so this deliberately emphasizes it. The earlier two-value objective cannot directly express this position-wise structure. Training-only projections were not shipped as an inference-time teacher.

The protocol set batch 96, expansion LR 0.0012, root LR 0.00032, weight decay 0.045, smoothing 0.035, temperature 2.5, clipped teacher margin ±5 and logit weight 0.42. Saturating the margin limits extreme gradients and also removes distinctions between many high-confidence targets. That tradeoff was quantified later. Teacher batches of 32, sharded targets and a bounded CPU plan were operational choices, not new sources of supervision.

### 7.2 The apparent 92.94% breakthrough that was not one

The selection split comprised **432 examples per label** carved out of training. Removing 864 internal roots from 6,911 distinct roots left 6,047 working roots. The later clean expanded set contained 66,215 labeled inputs. These sizes explain why the project alternates between 6,920, 6,911 and 6,047 roots. They are not three counts for one unchanged split.

The logit-only seed-17 internal best was 90.74%, and feature seed 29 reached 92.71% internally. Neither score is a test result. At 21:09 a preliminary feature model had reached 90.74% on the internal subset after two epochs. By 21:31 the best reported internal scores were 92.94% for features and 90.86% for CE. The corresponding core feature comparison on **actual SST dev** was only 80.16%. This changed the interpretation of the work. A split carved out of labeled training roots can look independent at the root level while still sharing useful related fragments with the fit. Later phrase-exposure experiments support this as a plausible contributor. They were conducted with different students and partitions, so they do not identify the exact cause or supply a numerical correction to the historical 92.94%.

### 7.3 An amended gate and an interrupted worker

The auxiliary plan initially contemplated extra training when an internal criterion was below 0.89, subject to remaining time. Internal scores comfortably exceeded it. The study recorded a **pre-test amendment** using actual dev performance and remaining compute rather than treating internal confidence as an adequate stopping criterion. Calling all later choices part of the initial protocol would be inaccurate. The matched seed-17 comparison remained distinct from the new deployment selection.

At 21:53 four of the five planned core runs were reported complete, with CE seed 29 still in progress. A turn boundary ended the subprocess. At 21:55 the log showed no completed epoch or checkpoint for that attempt. Only this unfinished replication was restarted from its locked seed and schedule. A conservative interruption charge was kept. By 22:07 the five core runs were reported complete. This is an example of when the conversational state and actual process state differed. The later project relied increasingly on durable terminal records rather than conversational phrases such as “running.”

### 7.4 Auxiliary movie snippets versus matched SST replay

The amended program continued a trained representation student on teacher-supervised snippets from unlabeled IMDb material, then consolidated on roots. The comparison gave another arm replay training rather than crediting every change to the outside snippets. The archive later reproduced the 22,000-snippet cache. The IMDb continuation achieved 712/872 (81.65%) on actual SST dev; replay achieved 81.42%, a difference of two correct decisions. Nothing here is a score on IMDb’s review test. Only the selected IMDb continuation entered the test opening from this auxiliary pair.

A separate train-only diagnostic checked whether the projection heads might be doing little more than matching a constant mean feature vector. The mean predictor had cosine loss 0.511 versus 0.163 for the trained heads. That did not support the stated trigger for centered-feature retraining, which was **not run**. This is different from the later parameter-centering intervention in the clause branch.

| Frozen representative | SST dev | Previously used SST test | Role |
|---|---:|---:|---|
| Feature student + IMDb continuation | **81.65%** | **82.76%, 1,507/1,821** | Selected deployment bundle |
| Representation, seed 17 | 80.16% | 81.71% | Primary feature comparison |
| Matched CE, seed 17 | 77.18% | 80.56% | Gold-only control in this architecture |
| Matched logit-only, seed 17 | 77.98% | 79.85% | Output-supervision control |

Features led logit-only by **+1.87 pp** with paired 95% interval **[+0.22, +3.51]**. The difference from CE was **+1.15 pp [−0.55, +2.80]**. These are secondary, item-resampling comparisons, not repeated-seed generalization guarantees. The test result of the IMDb continuation cannot isolate what IMDb added because its matched replay counterpart was not tested. Testing that counterpart after learning the winner’s score would itself have been another adaptive use of the test.

The stage charged 77.68 of 120 budgeted CPU minutes including the interruption provision. Four model bundles passed offline inference checks and 44 offline tests were reported. The v0.5.0 recommendation survived the rest of the project. It was a **standalone** binary student, but definitely not a no-pretraining-evidence experiment.

**Record:** [configs/repr-prespecified.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/repr-prespecified.json), [configs/repr-auxiliary.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/repr-auxiliary.json), `src/cpu_sentiment/repr_{data,model,train,amend,aux,deploy,refine}.py`, [docs/repr/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/PROTOCOL.md), [reports/repr/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md), [v0.5.0 release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.5.0). The notation in braces groups separate files.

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

<a id="part-v-rebuilding-the-student"></a>

# Part V. Rebuilding the student

## 19. The full-root L2-SP result: less drift, a small gain, worse loss

**27 Dec · 05:34 report UTC · Reused SST dev.** The first substantive result in the new window came from **recovering** the frozen eight models, not training eight more. The original execution plan and checkpoints were checked before scoring. This measured how much a preservation penalty changes an already competent decision boundary, conditional on a particular source and starting student. It did not test the same strategy at random initialization.

**Evidence:** [PR29](https://github.com/maxxie114/sentiment-transformer-experiment/pull/29) · [docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md) · [reports/full-root-penalty/report.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/full-root-penalty/report.json) · [src/cpu_sentiment/full_root_penalty.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/full_root_penalty.py)

The primary quantity was the mean of the four paired differences in binary accuracy. Each row compares two **new 126-update** continuations, not a historical 24-update control. “Fixed” and “lost” count correct classifications gained and lost by L2-SP relative to its own control. All columns use the same repeatedly reused original SST development split.

| Phrase source / continuation seed | Sham | L2-SP | Difference (pp) | Fixed / lost | Final distance from seed201, sham → L2-SP |
|---|---:|---:|---:|---:|---:|
| Old / 461 | 723 (82.91%) | 727 (83.37%) | +0.459 | 4 / 0 | 1.842 → 1.035 |
| Broad / 461 | 730 (83.72%) | 731 (83.83%) | +0.115 | 1 / 0 | 1.627 → 0.931 |
| Old / 467 | 729 (83.60%) | 731 (83.83%) | +0.229 | 3 / 1 | 1.835 → 1.034 |
| Broad / 467 | 727 (83.37%) | 731 (83.83%) | +0.459 | 4 / 0 | 1.679 → 0.965 |

The net change is `(12 − 1) / (4 × 872)`. These are **not 3,488 independent observations**. The anonymous change histogram records one character per table row, in order: `+` fixed, `-` newly wrong, `0` unchanged. Of 872 sentences, 862 never changed correctness, seven improved in just one pair, one improved in two, one improved in three and one became wrong in one pair. The histogram is a post-run diagnostic, not a new endpoint.

The predeclared descriptive 95% percentile interval was **[+0.086, +0.602] pp**. All 872 normalized sentence keys were distinct. A single draw of keys was shared across the four paired differences in each of 10,000 replicates (NumPy default RNG, seed 20270103). This conditions on these fixed runs. It does not cover seed-to-seed uncertainty, prior selection using this split, or generalization to unseen reviews. The two continuation seeds and two related phrase sources share one starting model. A positive interval here is not independent confirmation.

Mean final parameter distance fell from 1.746 to 0.991. Mean cross-entropy went **up** slightly, 0.56595 → 0.56629; the accuracy gain was not accompanied by better mean log loss. Earlier shorter continuations reached 735/872. That historical figure is useful context, not a matched estimate of the effect of training longer.

- The model is a three-block, width-256, 9,610,754-parameter student with originally random weights. It inherits pretrained SST-2 DistilBERT supervision and WordPiece vocabulary. These were **not** eight fresh initializations. There is no inference ensemble.
- Each arm used one shuffled pass over the **6,047 eligible** training roots, not all SST trees, and 4,032 draws from its 756-phrase cohort. Same-source pairs shared the plan, initial model, optimizer configuration, pre-forward RNG trace and final RNG state. Across sources the texts and difficulty differ. Exact-key screens cannot exclude ancestry or upstream teacher exposure. See cohort history, metadata correction and timing qualification.
- The precise loss in the frozen code is `0.70 × smoothed root CE + 0.30 × seed201 root KL + 0.40 × gold phrase KL + b × 0.005 × ||θ − θ201||²`. Both arms compute the penalty and a zero-weight phrase teacher KL. Only `b` changes, from 0 to 1. Global clipping can change the effective task gradient. Both arms use fused AdamW, LR 0.000065 and decay 0.02. The L2-SP paper motivates the penalty, not a promised effect for SST.
- The plan inspection found concatenated shuffled permutations, **not** 16 positive and 16 negative slots per batch. Positive counts ranged from 9–25 (461) and 10–23 (467); one batch for seed 461 duplicated a slot. Each phrase still appeared five or six times. With a batch mean, the last 47 roots each have 48/47 the coefficient of a root in a full batch. Both conditions share these details.
- The inherited split builder reads reused dev rows before fit for exclusion. No new dev predictions were made until all eight endpoints were frozen. **No original SST, IMDb or Yelp test input or answer was opened** for this study. A reused-dev result cannot clear the independent evidence gate for new weights. No weights, raw data or per-row predictions accompany this report.

The public handoff used a protocol ZIP at SHA-256 `79a65405883ae47eb4770e51dd37f426ce9c86229375960266fa894d808702fd`; the eight-model freeze was `cf19e88b8bddef919e9cbb70838b33e93ea5e7a064074f1a906d35d61b7a303b`. The later study readout covered 6,976 decisions and the retained result overlay reported 71 focused tests within 217 total. The repository integration record for the readout was PR29. PR numbers here describe integration, not the order in which the experimental ideas were conceived.

## 20. Fresh seeds and bounded edits: a different source of variation

**27 Dec · 05:34–05:49 UTC · Design and train-only measurements.** The project changed direction because repeated continuations of seed 201 could be insensitive to their starting point in precisely the wrong way: the same errors survived. The new study used three genuinely fresh starts, **503, 509 and 521**. Its primary question was edits minus clean replay. Annealing minus edits was secondary. Without an annealed clean-replay arm, the design could not estimate a complete two-by-two interaction. The feasibility history also records why the initially proposed 48:48 batch did not become the production recipe.

**Evidence:** [PR28](https://github.com/maxxie114/sentiment-transformer-experiment/pull/28) · `sst-fresh-seed-feasibility.zip → README.md` · `sst-fresh-seed-prefit-v1.zip → study/DESIGN.md`

`edit_screen.py` uses train trees aligned to all 8,544 canonical text/grade roots from the approved mirrors. It retains unambiguous eligible root witnesses, recovers the original expanded split, and excludes historical internal and dev matches under normalized keys and input tokenization. The inherited split routine also reads dev labels when reconstructing its historical exclusion; no dev inference or metric was used for this screen. It found **8,534** clean → edit pairs from **2,177 distinct witnessing train roots**, at most 19 per witness. Source labels were 3,764 negative and 4,770 positive. **Edited inputs have no human label.** `edit-screen.json` is an aggregate record, including the roster commitment. A second construction in the paired probe reproduced the exact digest.

One listed noun is substituted with another member of its class. Require a locally neutral leaf at the changed position and a neutral witness for the donor word elsewhere in eligible train data. Exclude nearby protected cues, invalid article transitions, very short rows, unknown WordPieces, length changes, more than one token difference, duplicate edited keys or token sequences, and matches to the screened clean/held inventories. The edit need not be grammatical or label-preserving: e.g. a genre change can materially alter the statement. No claim of full review/family disjointness, clean teacher pretraining, general linguistic neutrality, or absence of matches to unexamined text. No original test data were consulted, even for overlap checks. Future cache generation must report sign changes and margin shifts without dropping teacher-disagreeing edits.

The original 48:48 proposal would have consumed half of the supervised slots and given each available auxiliary pair about 27.2 exposures on average. The replacement schedule below kept the labeled data and reduced that repetition.

The selected training-only edits altered the teacher's top class in **26 of 8,534 pairs (0.305%)**: 18 negative-to-positive and eight positive-to-negative. These 26 changes came from 23 witnessing training trees. No edited example has a human label. This is neither a student score nor a measure of human agreement.

For a student, the unmodified teacher logits are not the actual training targets. Although all 8,534 pairs had different raw logits, **8,086 pairs (94.75%) had exactly identical two-class soft targets** after the specified ±5 margin cap and temperature 2.5. The median absolute probability change was zero. Among all pairs, the mean absolute change was 0.00248, or 0.248 percentage points. The edited token's median projected cosine distance was 0.14175 at teacher layer 3 and 0.01645 at layer 6. The CLS medians were only 0.00407 and 0.00142. See signal diagnostic and analysis code.

The cached panel contained 74,749 inputs across 37 shards: 66,215 genuinely labeled clean inputs and 8,534 teacher-only edits. It occupied 444,995,552 private array bytes. Spot checks re-scored 1,184 rows across the shards; that was a consistency check using the same teacher, not a second teacher. All 74,749 input mappings and 1,066,211 unpadded token positions were checked. Five same-label clean-input collision groups were retained but were neither edit sources nor root-only examples. The cache writer reported 465.78 seconds of wall time and 846.76 process CPU seconds; two threads and some overlapping test work make those different measures.

### The production update schedule

Each arm traverses seven 690-update expanded passes. Every primary row appears once per pass. Append 12 unlabeled views to up to 96 labeled examples (one batch has 71 labeled rows in each pass). Each pass includes 8,280 different auxiliary indices. Each index appears six or seven times across passes. Ordering aligns batch widths by rank to limit padding. The two examples of a pair have identical token lengths. Some examples can occur in both the main stream and a replay view. A changed view also changes the observed token types in the lexical loss. This contrast does not isolate text diversity from changes in teacher targets.

For step `j` starting at zero, `w = 1` in replay and edit, `w = 1 − j/4829` in anneal. Expansion loss:

```text
(1 − 0.42w) CE_primary + 0.42w KL_primary
+ w [0.125 KL_auxiliary + feature_schedule × (context + 0.36 lexical)]
```

Only the primary examples receive smoothed CE (0.035). The two KL terms use temperature 2.5, clipped teacher margin ±5 and temperature-squared scaling. The auxiliary coefficient is fixed on the short batch. Context loss averages two projected student heads and uses all unpadded positions plus a CLS term. Lexical loss uses observed unique IDs plus 256 sampled IDs. The context/type schedule is 1.80 for passes 1–2, 0.62 for 3–4 and 0.27 thereafter. Both auxiliary views and feature heads are omitted in the final four passes over gold roots, 63 updates each, using smoothed CE alone.

The expansion and root phases started separate fused AdamW optimizers, at 0.0012 and 0.00032 respectively, with weight decay 0.045 and norm clipping at 1. Each phase had 7% warmup and a cosine fall to 19% of peak. The fixed endpoint was 4,830 + 252 = 5,082. There was no intermediate accuracy selection. Checkpoints every 230 expansion updates and 63 root updates gave 25 states per arm. CPU random-state traces bound the lexical sampling and paired updates.

## 21. Why the teacher was not a score the student could inherit

**27 Dec · 07:39 diagnostic UTC · Historical inputs and training-cache analysis, no new endpoint.** The nine-arm program was already running when a separate audit examined the gap. The teacher’s **793/872** dev score and the student parent’s **729/872** were measured on the same split, but represented different resources. The audit tested several explanations against existing evidence rather than treating all of the gap as a single distillation failure. The controls that follow address only parts of this explanation.

**Evidence:** [PR31](https://github.com/maxxie114/sentiment-transformer-experiment/pull/31) · `sst-transfer-gap-audit-v1.zip → README.md` · `lengths.json` · `lengths.py`

### Context length on the recorded development inputs

The historical KD configuration used a teacher cap of 128. The representation protocol used 64 for both sides of training. Using pinned local tokenizers on the same 872 sentences, **the maximum was 60 WordPieces including CLS and SEP; the 95th percentile was 44**. Historical teacher-at-128, teacher-at-64 and student-at-64 produced identical input IDs on all 872 rows. The two dev mirrors also agreed on the uncapped token multiset.

### Capacity: the encoder comparison is more revealing than total parameters

| Tensor-header count | DistilBERT | Student |
|---|---:|---:|
| Total | 66,955,010 | 9,610,754 |
| Word embeddings | 23,440,896 | 7,813,632 |
| All contextual encoder blocks | 42,527,232 | 1,581,312 |
| Other tensors | 986,882 | 215,810 |
| Blocks / width / heads | 6 / 768 / 12 | 3 / 256 / 4 |

The teacher is **6.97×** as large overall and has **26.89×** as many parameters inside the contextual encoder blocks. The student's 30,522-row input embedding table alone accounts for **81.30%** of its deployable parameters. Counts exclude the train-only feature head. This is a real architectural asymmetry, **not** evidence that capacity causes a specific number of lost points. Block counts are not a FLOP ratio or information-theoretic ceiling.

The teacher had language pretraining and upstream task fine-tuning. Identity of the tokenizer is a much weaker condition than identity of learned contextual representations.

Token coverage audit: of 20,469 non-special dev token occurrences, none were `[UNK]`, but 471 (2.30%) used one of **440** WordPiece IDs absent from the 66,215-row clean training roster. **312/872 sentences** contained at least one such piece. The edits added no new token types. This is corpus exposure, not a measure of teacher familiarity or an error attribution. The lexical objective can still sample those IDs, the tokens may be compositional, and no errors were stratified by these rows. The finding applies to this training roster, not every earlier continuation.

### Teacher information: the logit path is demonstrably compressed

For a binary teacher, a shared offset cancels from softmax. With margin `m = logit_positive − logit_negative`, the actual loss uses `q = sigmoid(clip(m, −5, 5) / 2.5)`. Every positive margin above 5 maps to **0.880797**; every negative margin below −5 maps to **0.119203**. Temperature changes softness but cannot recover distinctions discarded by the cap.

| Pinned training roster | Outside ±5 | Outside ±5 and agrees with gold | Teacher vs gold disagreements, any margin |
|---|---:|---:|---:|
| All 66,215 primary examples | 61,862 (93.43%) | 61,728 (93.22%) | 761 |
| 6,047 root examples (subset) | 5,792 (95.78%) | 5,784 (95.65%) | 50 |

For those 61,728 examples the **class-probability target alone** is reproducible from the human label and a fixed confidence. The gradients are not the same as ordinary smoothed CE: temperature and weighting still matter. The teacher has upstream training exposure, so those disagreement counts are not validation statistics. Clipping may help by limiting overconfidence, including on the 134 saturated examples where the teacher disagrees with gold. We have measured signal compression, **not** shown that removing the cap helps.

The first completed initialization's training logs show a separate kind of clipping: global gradient norm above 1.0 on **98.1–98.4%** of first-pass updates, **5.1–16.8%** in the seventh pass and **0.4–1.2%** in the final root phase. This scales the combined gradient, not the teacher confidence. Loss coefficients also change across passes. These rates neither demonstrate an optimizer failure nor justify disabling clipping. No study checkpoint was run forward for this audit.

## 22. Nine full trajectories: clean replay, edited views and annealing

**27 Dec · 08:55 result; 09:00 delivery UTC · Reused SST dev.** The first recovery check stopped at update 230 rather than discarding a completed arm. Seed 503 replay subsequently finished from the saved state. At 06:51 three arms were complete; by 07:35 five were complete; the sixth, seed 509 replay, closed at 07:53:45. Seed 521 annealing finished by 08:12, replay at 08:35:47 and editing at 08:53:31. Those are training milestones, not nine validation looks. The freeze and audit covered all **45,738 optimizer updates**. A pre-fit verifier, a prepublished evaluator and the result package were separate deliveries.

**Evidence:** [PR28](https://github.com/maxxie114/sentiment-transformer-experiment/pull/28), [PR30](https://github.com/maxxie114/sentiment-transformer-experiment/pull/30), [PR33](https://github.com/maxxie114/sentiment-transformer-experiment/pull/33) · `sst-nine-arm-results-v1.zip → README.md` · `evidence/report.json` · `evidence/primary-audit.json` · `evidence/timing.json`

Cells give correct predictions out of 872, accuracy and cross-entropy (lower is better). The final row gives arithmetic means across the three initializations, not an ensemble score.

| Initialization | Clean replay | Rescored edit | Edit + annealing |
|---|---:|---:|---:|
| 503 | 695 · 79.70% · 0.6816 | 690 · 79.13% · 0.6811 | 692 · 79.36% · 0.7212 |
| 509 | 694 · 79.59% · 0.6844 | 692 · 79.36% · 0.7302 | 706 · 80.96% · 0.7315 |
| 521 | 690 · 79.13% · 0.7072 | 690 · 79.13% · 0.7111 | 685 · 78.56% · 0.7951 |
| **Mean** | **79.47% · 0.6911** | **79.20% · 0.7075** | **79.63% · 0.7493** |

The highest endpoint was 706/872, or 80.96%. Neither the fresh starts nor the more elaborate objective outperformed the earlier seed-201 research candidate on this familiar split.

### Paired changes

“Fixed / lost” counts cases the first method got right and the second got wrong, then the converse. A tie in total accuracy need not mean the predictions were identical: the two seed-521 models in the primary comparison exchanged 42 errors in each direction.

| Contrast | 503: pp · fixed / lost | 509: pp · fixed / lost | 521: pp · fixed / lost | Mean pp [descriptive 95%] | Seed SD, pp |
|---|---:|---:|---:|---:|---:|
| **Primary: edit − replay** | −0.573 · 42 / 47 | −0.229 · 46 / 48 | 0.000 · 42 / 42 | **−0.268 [−1.414, +0.879]** | 0.289 |
| **Secondary: anneal − edit** | +0.229 · 41 / 39 | +1.606 · 48 / 34 | −0.573 · 42 / 47 | **+0.420 [−0.765, +1.606]** | 1.102 |

- **Editing:** 130 corrections and 137 regressions across the three pairs. Across 189 distinct sentences, at least one seed changed correctness. The edits altered decisions without a net benefit in these runs.
- **Annealing:** 131 corrections and 120 regressions. Seed 509 contributed a net **+14**, more than the entire three-seed net **+11**. Cross-entropy increased relative to the edit arm on all three seeds. The mean accuracy alone conceals this instability.
- Both contrasts reuse the same 872 rows. One common vector of normalized-sentence group draws was used per bootstrap replicate for both contrasts and all seeds (20,000 draws; NumPy default RNG 20261227). All 872 normalized keys were distinct. Percentile intervals condition on these fixed fits. They do not resample initialization seeds, correct adaptive reuse of dev or establish review-level independence. The seed SD is the sample SD of the three paired effects. No confirmatory significance claim follows.

## 23. What if confidence was assigned to the wrong sentence?

**27 Dec · 09:11 outcome; 09:16 integration record UTC · Reused SST dev.** The previous edit experiment altered the input without changing most clipped class targets. Here the intervention acted on the assignment of teacher confidence itself. A rotated control was more informative than simply turning the entire teacher off: it could retain a distribution of targets while breaking their sentence-level association. Interpret this as an experiment on an already constrained continuation, not as an estimate of the total value of all teacher information.

**Evidence:** [PR32](https://github.com/maxxie114/sentiment-transformer-experiment/pull/32), [PR34](https://github.com/maxxie114/sentiment-transformer-experiment/pull/34), [PR35](https://github.com/maxxie114/sentiment-transformer-experiment/pull/35) · `sst-confidence-control-source-v1.zip → confidence-v1/DESIGN.md` · `sst-confidence-execution-lock-v1.zip` · `sst-confidence-results-v1.zip → README.md`

Each of the three clean-replay models in the parent experiment contributed its saved state after 4,830 expansion updates. A, B, C and D for one seed share this origin, the same 6,047 genuine training roots per pass, four passes, 252 updates, optimizer settings, batch order and stochastic trace. A is the already scored gold-only endpoint. We used its original prediction cache; **it was neither retrained nor scored again**. B, C and D are new root-only branches. There is no feature loss, edited input or synthetic human label in this phase.

| Condition | Root training objective |
|---|---|
| A · replay | Original smoothed gold cross-entropy only |
| B · capped | Gold plus teacher probabilities with the original ±5 margin cap |
| C · aligned | Gold plus ordered teacher confidence assigned to each original sentence; mean matched to B by stratum |
| D · rotated | As C, but confidences shifted among roots within each stratum; same histogram and same teacher class |

B–D mix 58% smoothed gold CE and 42% temperature-scaled KL (T = 2.5). Strata separate gold class, teacher sign and token-length band. The target audit shows that C and D differed on **all 6,047 rows** after float32 conversion, with a mean absolute probability change of 0.03646. Mean matching was performed in float64. All three seeds use the **same single deterministic rotation**, not three independent randomizations. The comparison does not isolate every possible confidence transformation. B versus A changes both the teacher term and CE weighting.

### Every final endpoint

Each cell is **correct out of 872 · accuracy · log loss**. Means are across the three seeds, not an ensemble.

| Seed | A · replay | B · capped | C · aligned | D · rotated |
|---|---:|---:|---:|---:|
| 503 | 695 · 79.70% · 0.6816 | 700 · 80.28% · 0.7867 | 701 · 80.39% · 0.7287 | 695 · 79.70% · 0.7672 |
| 509 | 694 · 79.59% · 0.6844 | 695 · 79.70% · 0.7929 | 700 · 80.28% · 0.7342 | 701 · 80.39% · 0.7815 |
| 521 | 690 · 79.13% · 0.7072 | 691 · 79.24% · 0.8082 | 687 · 78.78% · 0.7517 | 691 · 79.24% · 0.8171 |
| **Mean** | **79.47% · 0.6911** | **79.74% · 0.7959** | **79.82% · 0.7382** | **79.78% · 0.7886** |

Seed columns show **fixed / newly wrong** when moving from the second condition to the first. Accuracy estimates and sample SDs are in percentage points (pp); negative log-loss change is better. Values come from the locked report, with differences computed before rounding.

| Difference | 503 | 509 | 521 | Mean pp [descriptive 95%] | Seed SD pp | Mean Δ log loss |
|---|---:|---:|---:|---:|---:|---:|
| **C − D, primary** | 8 / 2 | 10 / 11 | 8 / 12 | **+0.038 [−0.497, +0.573]** | 0.588 | −0.05044 |
| C − B | 5 / 4 | 10 / 5 | 9 / 13 | +0.076 [−0.459, +0.612] | 0.517 | −0.05777 |
| B − A | 13 / 8 | 11 / 10 | 18 / 17 | +0.268 [−0.420, +0.956] | 0.265 | +0.10487 |

The primary net changes were **+6, −1 and −4**. Of 872 unique normalized sentences, 822 never changed correctness between C and D. On 49 sentences only one of the three seed pairs changed, and one sentence changed in two pairs. None changed in the same direction at all three seeds. The net difference was 2,088 vs 2,087 correct **seed–sentence observations**, not 2,616 independent sentences.

Log loss told a more favorable but narrower story: alignment improved on rotation at every start, 0.7382 versus 0.7886 on average. Yet gold-only replay had lower loss than any of the three teacher-supervised root branches at every start. The best new count was 701/872, reached by two variants. Nine new 252-update branches and three archived replay references answered this question; they were not twelve new 5,082-step fits.

## 24. The six-block comparison and the cost of depth

**27 Dec · 09:19 launch record to 11:17 delivery UTC · Reused SST dev, paired fresh starts.** The source and pre-fit measurements preceded an actual resource failure. Seed 503 committed step 230 at 09:20:59. The original trainer exited 137; the first recovery attempt also hit the memory limit before step 460. The retained 230-step state, not an initial seed reset, was the recovery point. At 09:31 the new worker had committed step 460; it reached 2,990 at about 09:48. The three terminal completions were recorded at 10:04:52, 10:39:08 and 11:14:31 respectively. Completion evidence for a subset was never the whole-panel accuracy result.

**Evidence:** [PR36](https://github.com/maxxie114/sentiment-transformer-experiment/pull/36), [PR37](https://github.com/maxxie114/sentiment-transformer-experiment/pull/37), [PR38](https://github.com/maxxie114/sentiment-transformer-experiment/pull/38), [PR39](https://github.com/maxxie114/sentiment-transformer-experiment/pull/39) · `experiments/depth_six_v1/` · `completion-503/README.md` · `results-v1/README.md`

Each accuracy uses the same 872 dev sentences. Changes are six minus three, computed before rounding. “Fixed / lost” are paired correctness changes, not changes in confidence. Lower log loss is better.

| Seed | Three blocks | Six blocks | Change, pp | Fixed / lost | Log loss, three → six |
|---|---:|---:|---:|---:|---:|
| 503 | 695 · 79.70% | 673 · 77.18% | −2.523 | 47 / 69 | 0.6816 → 0.6419 |
| 509 | 694 · 79.59% | 697 · 79.93% | +0.344 | 49 / 46 | 0.6844 → 0.6903 |
| 521 | 690 · 79.13% | 675 · 77.41% | −1.720 | 43 / 58 | 0.7072 → 0.7225 |
| **Mean** | **79.47%** | **78.17%** | **−1.300** | **139 / 173 total** | **0.6911 → 0.6849** |

Across the three pairs, the net changes were −22, +3 and −15, or **34 fewer correct seed–sentence decisions**. They are not 2,616 independent sentences. At least one seed changed correctness on 230 distinct sentences. Two sentences improved for all three seeds; no sentence worsened for all three. The aggregate deficit came from many changes, not one common set of failures. Log loss decreased by 0.00620 on average, driven by seed 503. The other two seeds had higher log loss. This does not establish a general calibration benefit.

**Uncertainty.** The sample SD of the three paired accuracy effects is 1.479 pp. Each of 20,000 prespecified draws resampled normalized-sentence groups with replacement and used the same draw for all seed pairs (NumPy default RNG 20261229). All 872 groups were distinct. The reported percentile interval includes zero; a small positive effect cannot be excluded on this analysis. It conditions on these models and does not account for seed sampling, adaptive reuse, possible film/review clustering or prior teacher exposure. It is not a confirmatory population interval.

- Both student lineages began from random weights and used the pretrained WordPiece vocabulary and supervision from pretrained SST-2 DistilBERT. No teacher weights or trained three-block tensors were loaded into the new starts. The teacher is not an inference component. Width 256, input limit 64, data, batch plans, objectives and learning-rate schedules stayed fixed.
- Common blocks were placed at six-block positions 1, 3 and 6. Blocks 2, 4 and 5 were independently initialized, with separate dropout random streams. Teacher features at layers 3 and 6 were matched to student layers 2 and 3 of three, or 3 and 6 of six. All 25 stochastic trace prefixes per seed and terminal RNG states matched their paired replay controls. This pairs sampling and shared random draws, not hidden activations or gradients.
- Contextual parameters doubled from 1,581,312 to 3,162,624, while total deployed parameters rose from 9,610,754 to 11,192,066. Each student had 4,830 expansion updates over seven passes of 66,215 labeled inputs, with extra clean teacher-only replay, then 252 updates over four gold-only passes on 6,047 roots. No seed substitution, intermediate scoring, best-checkpoint selection or architecture-specific retuning. These are **equal-update, not equal-compute** results; extra depth also changes optimization.

A separate, exploratory coverage analysis divided the 872 dev sentences by whether every content piece appeared in the clean training roster. The three-block references were correct on 1,365/1,680 covered start–sentence decisions. Even a perfect score on the other 312 sentences at all three starts would leave those observed covered errors. Simply repairing the missing-context cases without losing or improving anything else would not have carried the observed mean to 90%. This conditional calculation is not a general performance bound.

### Recovery and compute

| Seed | Three-block segment wall, s | Six-block segment wall, s | Six-block ledger, s | Six-block process peak, MiB |
|---|---:|---:|---:|---:|
| 503 | 1,109.68 | 2,020.12 | 2,394.59 | 2,250.10 |
| 509 | 1,026.69 | 1,943.92 | 1,946.64 | 2,060.14 |
| 521 | 1,136.87 | 1,896.36 | 1,899.20 | 2,095.91 |
| Total | 3,273.24 | 5,860.40 | 6,240.43 | — |

Seed 503 had two OOM interruptions. Both open reservations (0002 and 0004) charged 180 seconds each, with **no refund**. The successful recovery used the installed jemalloc allocator and left 5.4073 seconds on the original ledger. Seeds 509 and 521 used that same process-local allocator throughout. There were no further observed memory kills. No model, optimizer, batch size, thread count, seeds or precision changed. The synthetic checks were not proof of invariance of all floating-point operations.

## 25. Residualizing the teacher’s type-specific context

**27 Dec · 11:21 diagnostic to 12:33 delivery UTC · Reused SST dev; auxiliary diagnosis training-only.** The depth result left open whether the additional teacher targets were asking for features a compact network could already predict from type identity. A training-only decomposition motivated changing what each content-token target meant rather than increasing the number of layers. The 503 state recorded at 2,760 was a planned boundary, not an accuracy-bearing checkpoint. Seed 503 finished at 11:46:12, seed 509 at 12:05:47 and the final worker at 12:29:09. This was another 15,246 task updates, not a cumulative continuation of the deeper models.

**Evidence:** [PR40](https://github.com/maxxie114/sentiment-transformer-experiment/pull/40), [PR41](https://github.com/maxxie114/sentiment-transformer-experiment/pull/41), [PR42](https://github.com/maxxie114/sentiment-transformer-experiment/pull/42) · `experiments/type_context_v1/` · `training-503-509/README.md` · `results-v1/README.md`

Every row compares two three-block, width-256, randomly initialized students with the same seed-specific starting tensors, batch plan, random streams and learning rates. They use a pretrained WordPiece vocabulary and training supervision from a pretrained SST-2 DistilBERT. Neither student needs the teacher at inference. No learned control tensors initialized a treatment. Only the three new endpoints were scored; the existing replay predictions were reused by hash.

| Seed | Replay | Type-context | Δ pp | Corrected / newly wrong | Log loss: replay → treatment |
|---|---:|---:|---:|---:|---:|
| 503 | 695/872 · 79.70% | 702/872 · 80.50% | +0.803 | 46 / 39 | 0.6816 → 0.6705 |
| 509 | 694/872 · 79.59% | 685/872 · 78.56% | −1.032 | 40 / 49 | 0.6844 → 0.7495 |
| 521 | 690/872 · 79.13% | 686/872 · 78.67% | −0.459 | 36 / 40 | 0.7072 → 0.7548 |
| **Mean** | **79.47%** | **79.24%** | **−0.229** | **122 / 128 total** | **0.6911 → 0.7249** |

Net changes were +7, −9 and −4, giving 2,073 versus 2,079 correct seed–sentence decisions. The 2,616 decisions per condition are **not independent sentences**. At least one seed changed correctness on 183 of the 872 sentences. Only two sentences changed from wrong to right for all three seeds, and one changed the other way for all three. The mean log-loss change was +0.03386.

The primary estimate is the arithmetic mean of paired `context − replay` accuracy differences. Their sample SD was 0.939 pp. The prespecified percentile interval used 20,000 shared draws over normalized-sentence groups with NumPy RNG seed 20261230. All 872 keys were distinct. It conditions on the fitted models and does not address model selection across earlier experiments, seed sampling, upstream exposure or possible clustering by film or review. The earlier controls and earlier development findings were known before designing this study.

For each non-special content occurrence, let `u` be its unit projected layer-3 teacher vector, `S[w]` the sum of such vectors for its token ID, and `n[w]` that ID’s count. Training used `u − 0.90 × S[w] / (n[w] + 16)` in the inherited cosine loss. The fitted table used all 745,920 content occurrences from 66,215 genuine clean training rows, with no dev labels or tokens used to fit the table. The teacher’s class logits and upper-layer targets, lexical supervision, boundary tokens, model, optimizer and final gold-only phase stayed unchanged. The change perturbed decisions, but the high train-only lookup cosine did **not** translate into a reliable gain from subtracting the mean. Removing useful lexical evidence is one possible explanation; it was not isolated as a cause.

The post hoc coverage split did not localize all errors to missing contexts: 51 of the 83 sentences missed by every one of these six endpoints were in the covered group. A token being present somewhere in training is a weak form of contextual knowledge. That observation motivated the next investigation.

<a id="part-vi-lexical-and-compositional-interventions"></a>

# Part VI. Lexical and compositional interventions

## 26. A striking cosine score on tokens that were never read

**27 Dec · 12:37 report UTC · Training artifacts only.** Instead of asking whether another training recipe would help, the project first checked whether the existing lexical loss did what it appeared to do. The revealing distinction was between an unweighted average over vocabulary entries and an average reflecting the positions that students actually saw. The conclusion below refers to that historical representation space, not the later lexical teachers fitted from counts.

**Evidence:** [PR44](https://github.com/maxxie114/sentiment-transformer-experiment/pull/44) · [experiments/lexical_transfer_v1/diagnostic/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/diagnostic/README.md) · `sst-lexical-transfer-diagnostic-v1.zip`

For each non-special vocabulary ID, take the cosine of the student's **input embedding** and its own 256-dimensional target. The target is a centered principal-component projection of a pretrained, SST-2-fine-tuned DistilBERT word embedding (pinned projection code). The students started randomly. Each expansion update trained the lexical loss on observed IDs and 256 uniformly sampled IDs. An ID absent from all clean text can still get lexical updates. Unlike observed IDs, it receives no contextual sentence gradient through an input occurrence. Both arms use only clean text, with identical replay, RNG and learning rates within each pair.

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

### Is there polarity information in the target geometry?

Among **1,804 distinct** WordPiece IDs with a labeled training example consisting of only that ID between the two boundaries, the closest **other** ID in the projected teacher space shared the training label **1,531 times (84.87%)**. Expected agreement for an ID chosen uniformly from all others is **52.61%**, accounting for class counts. Negative anchors linked to 555 negative and 140 positive neighbors; positive anchors linked to 133 negative and 976 positive neighbors. Each directed edge uses cosine, excludes self and breaks ties by lower ID. Duplicate IDs are collapsed; contradictory labels would fail the audit.

**This is a relation between training labels, not held-out accuracy.** The teacher was already fine-tuned on SST-2. Label exposure upstream, repeated fragments, related words, reverse edges and shared neighbors all matter. One-piece phrases are not full sentences. The result provides a reason to test lexical learning, not evidence of independent generalization.

## 27. Lexical priming changed the embeddings more than the decisions

**27 Dec · 12:40 design to 13:44 readout UTC · Reused SST dev.** A separate period of lexical learning was intended to give the input table time to align before ordinary sentence gradients competed with the vocabulary objective. The first seed finished by 12:59:01, the first two were documented at 13:19, and the last resumed from the verified step-1,380 state without repeating lexical priming. The final process ended at 13:41:14. A later expired process handle did not mean that fitting was incomplete.

**Evidence:** [PR43](https://github.com/maxxie114/sentiment-transformer-experiment/pull/43), [PR45](https://github.com/maxxie114/sentiment-transformer-experiment/pull/45), [PR47](https://github.com/maxxie114/sentiment-transformer-experiment/pull/47) · `experiments/lexical_transfer_v1/prefit/` · `training-503-509/README.md` · `results-v1/README.md`

| Seed | Replay correct | Primed correct | Δ pp | Fixed / newly wrong | Log loss, replay → primed |
|---|---:|---:|---:|---:|---:|
| 503 | 695/872 · 79.70% | 696/872 · 79.82% | +0.115 | 47 / 46 | 0.6816 → 0.6954 |
| 509 | 694/872 · 79.59% | 702/872 · 80.50% | +0.917 | 50 / 42 | 0.6844 → 0.6835 |
| 521 | 690/872 · 79.13% | 690/872 · 79.13% | 0.000 | 43 / 43 | 0.7072 → 0.7148 |
| **Mean** | **79.47%** | **79.82%** | **+0.344** | **140 / 131 total** | **0.6911 → 0.6979** |

There were 2,088 correct decisions vs 2,079 across the same 2,616 seed–sentence pairs. These are **not** 2,616 independent examples. At least one seed changed correctness for 197 sentences; 87 had a net gain across seeds, 85 a net loss, and 25 had offsetting changes. Only two sentences were corrected by all three seeds and two regressed in all three. The paired sample SD across seeds was 0.500 pp. Mean cross-entropy change was +0.006866 (lower is better).

The locked primary statistic is the mean of the three paired primed-minus-replay accuracy differences. We used 20,000 shared resamples of normalized-sentence groups (872 distinct keys; NumPy default RNG seed 20261231). The descriptive percentile interval conditions on the trained models. It does not account for the accumulated development-set reuse, possible review-level dependence, upstream exposure or selecting this experiment after seeing earlier results. The interval is compatible with a modest loss or gain, not proof of equivalence. No checkpoint, decision threshold, seed or new data split was selected by score.

### Intervention and manipulation check

Each new student began with the same random tensors as its seed-matched three-block, width-256 control. The study first trained just its 30,418 eligible input embedding rows, IDs 104–30,521, with 12 full-batch SGD steps at rate 0.06. Each step minimized the sum of cosine distances to the existing projected teacher word embeddings. The analytic update was checked against autograd. No teacher parameter tensor was assigned to the student. However, the primed students entered sentence training **after extra pretrained supervision and compute**. This is not training without pretraining and not a pure timing comparison.

The vocabulary-wide mean cosine rose from approximately zero to 0.7234 during priming. The distinct, prespecified check below weights token types by their **745,920 clean training positions**, excluding boundary tokens and padding. It measures alignment, not sentiment accuracy. Values are replay → primed.

| Seed | First task pass (690) | Expansion end (4,830) | Endpoint (5,082) |
|---|---:|---:|---:|
| 503 | 0.1542 → 0.7317 | 0.3632 → 0.7331 | 0.3623 → 0.7316 |
| 509 | 0.1761 → 0.7330 | 0.3939 → 0.7312 | 0.3935 → 0.7302 |
| 521 | 0.1605 → 0.7352 | 0.3592 → 0.7329 | 0.3588 → 0.7314 |
| **Mean** | **0.1636 → 0.7333** | **0.3721 → 0.7324** | **0.3715 → 0.7311** |

The higher alignment persisted in every run. The evidence does not show that poor lexical alignment alone explains the task gap. Higher cosine in a particular coordinate system can coexist with less useful sentence-level predictions.

A secondary coverage split was descriptive. The manipulation improved target alignment, but the accuracy comparison still had to stand on its own.

## 28. Is useful sentiment direction lost in projection?

**27 Dec · 13:47 report UTC · Readout on training folds only.** A higher cosine to an imperfect projection is not necessarily a better classifier. A simple readout asked whether the uncompressed teacher embedding space retained information about training-root polarity that the leading-coordinate representation discarded. The model used to test this hypothesis was a diagnostic head, not an exported Transformer.

**Evidence:** [PR46](https://github.com/maxxie114/sentiment-transformer-experiment/pull/46) · [experiments/lexical_transport_v1/readout/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/README.md) · `sst-lexical-readout-v1.zip`

**Full 768-coordinate input embeddings gave the ridge head 74 more correct training-fold decisions than the 256 leading coordinates.** The full view agreed with 5,028/6,047 human training labels (83.15%); the leading view agreed with 4,954 (81.92%). The difference is **+1.224 percentage points** from raw counts. The direction was the same in all five folds. Rounding the leading projection to the exact cached float16 representation did not change a single prediction.

| Frozen feature view | Correct / 6,047 | Agreement | Fixed / lost vs leading | Signed-score MSE |
|---|---:|---:|---:|---:|
| Full centered teacher (768) | 5,028 | 83.15% | 212 / 138 | 0.5435 |
| Leading PCA (256) | 4,954 | 81.92% | 0 / 0 | 0.5603 |
| Persisted float16 projection | 4,954 | 81.92% | 0 / 0 | 0.5603 |
| Remaining PCA (512) | 4,441 | 73.44% | 500 / 1,013 | 0.7224 |
| Leading PCA, token IDs shuffled | 3,862 | 63.87% | 464 / 1,556 | 0.8794 |
| Sparse WordPiece counts | 4,506 | 74.52% | 444 / 892 | 0.7344 |

The leading components retain 66.01% of centered vocabulary variance. Against that view, the full view gains **14, 15, 14, 14 and 17** correct training-fold decisions out of 1,175, 1,244, 1,205, 1,209 and 1,214, respectively. The full and leading scores are highly correlated (0.9786). The result motivates preserving task-relevant directions outside the PCA target, but does not isolate dimensionality from regularization, prove that any particular component caused the difference or warrant a new model claim. The training sets overlap across folds.

The fixed design uses 139,747 content occurrences from the 6,047 clean training roots. There were 6,047 distinct content-ID multisets. For each view, sum the token vectors and divide by the square root of content length. Fit only on the other four folds with an unpenalized intercept, targets ±1 and L2 penalty equal to the centered design's squared Frobenius norm divided by 1,024. No tuning or threshold search. The representation cannot model order. MSE uses raw scores, not probabilities. The teacher is the pinned pretrained SST-2 DistilBERT. The earlier PCA projection was reproduced exactly after rounding.

## 29. One-axis lexical transport and the 84.40% observation

**27 Dec · 13:49 pre-fit; reported by 13:56 UTC · Reused SST dev, post-training model construction.** The next intervention was deliberately small in rank, not another full training trajectory. It edited a direction of already trained embeddings and compared two source spaces. The best single accuracy in this report occurs in the **secondary** source variant. Publishing it as the winner of the primary test would reverse the actual selection rule.

**Evidence:** [PR47](https://github.com/maxxie114/sentiment-transformer-experiment/pull/47) · `experiments/lexical_transport_v1/prefit/` · `results-v1/README.md` · `sst-lexical-transport-results-v1.zip`

For each of the four full-root L2-SP parents, a regularized linear readout of input embeddings was fitted using only 6,047 labeled training roots. A separate readout was fitted on a pretrained SST-2 DistilBERT vocabulary view, either all 768 coordinates or the leading 256 principal components. Each student embedding was moved halfway toward the teacher-view **scalar polarity score** along its own fitted direction. This is a single rank-one table update before rounding. The linear readouts are discarded. Each result remains one three-block, width-256 Transformer, without an extra classifier, ensemble or inference-time teacher.

Both variants used the same four parents. “Leading” denotes the leading-coordinate projection, not the leader of a performance table.

Every count is out of 872. The parent columns are unchanged, hash-verified historical measurements. Full is primary; leading is the projection comparison. Log losses use natural logarithms (lower is better).

| Parent | Unchanged | Leading 256 | Full 768 | Log loss: unchanged / leading / full |
|---|---:|---:|---:|---:|
| Old 461 | 727 | 734 | 734 | 0.56862 / 0.55708 / 0.55758 |
| Broad 461 | 731 | 728 | 731 | 0.55941 / 0.54797 / 0.54817 |
| Old 467 | 731 | 736 | 733 | 0.57281 / 0.55965 / 0.56061 |
| Broad 467 | 731 | 734 | 732 | 0.56432 / 0.55225 / 0.55347 |
| **Mean** | **83.716%** | **84.060%** | **84.002%** | **0.56629 / 0.55424 / 0.55496** |

| Contrast | Fixed / lost | Δ accuracy (pp) | SD across parents (pp) | Descriptive 95% interval (pp) | Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Full − unchanged** | **39 / 29** | **+0.287** | **0.357** | **[−0.459, +1.061]** | **−0.01133** |
| Full − leading | 13 / 15 | −0.057 | 0.303 | [−0.459, +0.344] | +0.00072 |
| Leading − unchanged | 41 / 29 | +0.344 | 0.495 | [−0.373, +1.089] | −0.01205 |

Full vs unchanged corrected/lost 11/4, 8/8, 10/8 and 10/9 decisions in table order. The report contains all 12 endpoints and all pair-level changes. The arithmetic mean across fixed parents was resampled using 20,000 common normalized-sentence group draws for all three contrasts, NumPy RNG 20270102 (872 distinct keys). Intervals condition on these models, ignore review dependence and do not adjust for repeated development-set use or earlier design choices. None excludes zero. Improved log loss is not evidence of improved calibration by itself.

Only **34 distinct sentences** changed correctness in at least one full-vs-unchanged pair. Three were corrected for every parent and one regressed for every parent. A post-hoc anonymous joint count shows that 128 sentences were missed by all four unchanged models. Only nine of those were recovered by any of the eight variants; **119 sentences were missed by all twelve**. Conversely, 708 were correct for all twelve. This was computed from the already audited predictions without another model pass.

Even a hypothetical selector that always picked a correct binary decision whenever one was available among these fixed endpoints would get at most 753/872 (86.35%) on these rows. That is arithmetic, not a deployable result or a ceiling on other models. It applies only to picking among the existing hard decisions. No answers were used to train a routing rule. The result argues against spending the next experiment selecting among minor variants of the same backbone.

### Preserving the identity of the exploratory maximum

The specific frozen endpoint was `old-l2sp-467-leading.safetensors`, from the 467 continuation on the old cohort. Its observed 736 correct are seven more than seed 201 on the same development split, not seven additional verified generalizations on an unseen test. The scores of all eight constructed endpoints and their four parents together accounted for **10,464** decisions in that comparison; **3,488** were reused parent predictions. A retained tensor file does not by itself say which projection, control or denominator produced a published percentage. The bundle metadata and result table do.

## 30. Forty-three endpoints and the limits of an oracle

**27 Dec · 13:54 analysis; 14:12 replacement package UTC · Cached reused-dev decisions.** The first twelve-model group and the 119 rows in this analysis are defined by this study’s membership. Do not infer that a different earlier continuation audit with the same count of persistent misses necessarily identified the same sentence set. The practical issue is whether different recipes consistently solve these cases, not whether an oracle can find one successful guess among many.

**Evidence:** [PR51](https://github.com/maxxie114/sentiment-transformer-experiment/pull/51) · [experiments/error_overlap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md) · `error_overlap_v1/overlap.py` · `error_overlap_v1/results.json`

**Of the 119 sentences missed by all twelve models in the previous comparison, 72 were answered correctly by at least one of the 27 other students. But just 21 were recovered by all three seeds of any one alternative recipe.** On the remaining 51 recovered sentences no single recipe succeeded at all three starts. Another **47** were missed by every one of the 43 archived endpoints.

The related block has four full-root L2-SP controls and four sham siblings, plus the eight lexical transport variants. All descend from seed201. Adding the four sham runs to the previously analyzed twelve did not reduce the 119 common misses. The other 27 use three different starts (503, 509, 521) and nine recipes. The confidence branches share early training, and variants share substantial training data, initialization, WordPiece vocabulary and pretrained SST-2 DistilBERT supervision. These are not 43 independent fits. All are students of random-initialization lineage.

| 16 related models ↓ / 27 alternatives → | All correct | Mixed | All wrong |
|---|---:|---:|---:|
| All correct | 489 | 216 | 1 |
| Mixed | 3 | 42 | 2 |
| All wrong | 0 | 72 | 47 |

Disagreement creates opportunities **and** regressions. For example, 217 sentences that all 16 related models classified correctly had at least one mistake among the alternatives. An observed correct alternative is not a rule for recognizing that answer at inference. No evaluation example is picked for training.

Of the 119 common misses, only 21 were answered correctly by all three starts of at least one alternative recipe. Fifty-one were recovered less consistently. Forty-seven were missed across the complete collection. The 903 possible pairs reuse models and sentences and do not supply 903 independent tests.

**Package correction.** The authoritative cleaned overlap archive is `sst-error-overlap-43-clean-v1.zip`, directory `error_overlap_v1/`. Use `overlap.py` and `results.json` for the **43 endpoints and 37,496 decisions**. Two extra entries reported in another extraction could not be reproduced in the original byte-identical nine-payload-plus-manifest ZIP. It was not established that the extra files came from the distributed ZIP. A fresh extraction into an empty directory avoided treating `error_overlap.py` and `report.json` from a different inventory as alternative results. This was an integration clarification, not another evaluation.

## 31. Clause order as a controlled synthetic behavior

**27 Dec · 13:57 screen UTC · Counterbalanced constructed inputs, not a labeled benchmark.** If the teacher handled a particular contrast reliably and the student did not, it seemed possible to teach that contrast directly. A training-derived screen measured the change attributable to connective choice and order rather than simply comparing the average sentiment of two clauses. A passing screen justified the transfer test. It could not certify the teacher as a human annotator of the constructed sentences.

**Evidence:** [PR48](https://github.com/maxxie114/sentiment-transformer-experiment/pull/48) · [experiments/clause_interaction_v1/screen/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/README.md) · `sst-clause-interaction-screen-v1.zip`

**The local teacher changed its response substantially with the connective. The older student barely changed on average.** In 1,133 counterbalanced training-derived sets the mean interaction was **+0.50682** for SST-2 DistilBERT and **+0.00304** for the `old-l2sp-461` Transformer. All three pre-specified screening criteria passed. This licenses a separate controlled research comparison under the design, **not a model release or an accuracy claim**.

The 4,532 newly constructed inputs had **no human sentence labels**. The source judgments were used only to pair one positive and one negative training fragment of the same WordPiece length. Both models had prior exposure to the training domain. No original development sentence, independent evaluation sentence or test sentence was scored. Original train/dev mirror text was used only for exact overlap rejection. All 284 reserved source pairs remained unscored. No previously scored input was intentionally replayed; exclusions cover the specific sources in the screening design, not unknown upstream corpora or sealed tests.

Let N and P denote negative and positive source fragments. For each connective, compare `N, connective P` with `P, connective N`. Both have exactly the same tokens in different orders. Let `D` be half the first signed score minus half the second, where the signed score is `tanh((positive_logit − negative_logit)/5)`. The main quantity is **I = (D_but − D_although)/2**. A pure token bag cannot produce it. A model can also show many order reversals without responding differently to the two connectives. This is why reversal counts alone are insufficient.

| Quantity | Teacher | Student |
|---|---:|---:|
| Mean D, “but” | +0.64845 | −0.01726 |
| Mean D, “although” | −0.36519 | −0.02335 |
| Mean I | +0.50682 | +0.00304 |
| Median I | +0.50242 | +0.00086 |
| Strictly positive I | 1,131 / 1,133 | 626 / 1,133 |
| Both D_but > 0 and D_although < 0 | 1,082 | 82 |
| Hard-label change after swapping, “but” | 904 | 212 |
| Hard-label change after swapping, “although” | 501 | 192 |

Mean teacher minus student I was **+0.50378**; median +0.50136. Teacher I exceeded student I in 1,127 pairs. The teacher exceeded the fixed mean threshold of 0.10, the 70% positive-direction threshold and the 0.05 teacher–student gap. These thresholds were fixed in a local lock before either scoring pass; this is not an independently timestamped preregistration. The teacher may itself be applying a shortcut. Some joined snippets are awkward or incoherent, and natural mixed reviews need not emphasize either clause in a fixed way. The result does not show that the teacher is right, that the student is wrong, or that matching the behavior improves SST.

## 32. Learning a connective interaction without gaining accuracy

**27 Dec · 14:01 design; 14:08 readout UTC · Reserved synthetic pairs and separate reused SST dev.** The protocol deliberately retained the same ingredients on both sides except for the targeted interaction. This let the project distinguish three possibilities: the behavior could fail to transfer; it could transfer without improving sentence accuracy; or it could transfer and improve both. The second occurred. The natural-sentence diagnostic was a later attempt to understand the failure, not a new selection rule.

**Evidence:** [PR49](https://github.com/maxxie114/sentiment-transformer-experiment/pull/49), [PR50](https://github.com/maxxie114/sentiment-transformer-experiment/pull/50) · `experiments/clause_interaction_v1/prefit/` · `results-v1/README.md` · `sst-clause-interaction-results-v1.zip`

| Shuffle | Zero interaction (`null`) | Full teacher (`true`) | Fixed / newly wrong vs null | Log loss: null → true |
|---|---:|---:|---:|---:|
| 557 | 713/872 · 81.77% | 712/872 · 81.65% | 33 / 34 | 0.48992 → 0.56711 |
| 563 | 713/872 · 81.77% | 708/872 · 81.19% | 32 / 37 | 0.46994 → 0.54324 |
| **Mean** | **81.77%** | **81.42%** | **65 / 71 total** | **0.47993 → 0.55517** |

The unchanged parent, `old-l2sp-461`, scored **727/872 (83.37%)** with log loss **0.56862**. Both new conditions reduced log loss relative to that historical value, but both made more wrong decisions. Lower loss is not itself proof of better calibration. The two null runs had the same correct count, not necessarily the same decisions.

| Contrast | Fixed / lost across shuffles | Mean Δ pp | SD pp | Descriptive 95% interval pp | Mean Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Full − null** | **65 / 71** | **−0.344** | **0.324** | **[−2.122, +1.376]** | **+0.07524** |
| Full − parent | 47 / 81 | −1.950 | 0.324 | [−3.670, −0.229] | −0.01345 |
| Null − parent | 39 / 67 | −1.606 | 0.000 | [−3.211, 0.000] | −0.08869 |

The primary comparison changed correctness for at least one shuffle on 84 distinct sentences, improving both shuffles on 23 and worsening both on 29. The same 872 rows are counted in both shuffles. Both start from the same previously trained weights, not independent random starts. Raw seed counts, precision and all secondary outcomes are in the locked report.

### Did the intended behavior change?

For an opposite-polarity source pair N and P, measure the signed sentiment score `s = tanh((positive_logit − negative_logit)/5)`. For each connective, `D` is half the difference between scores for N-then-P and P-then-N. Interaction **I = (D_but − D_although)/2** is zero for a token-bag classifier and cancels an order effect equal for both connectives on that score scale. Positive I is not a gold answer. “Both directions” counts pairs with D_but positive and D_although negative.

| On 284 reserved pairs | Mean I | Mean absolute distance from teacher I | Both directions |
|---|---:|---:|---:|
| Pretrained teacher | +0.50954 | 0 | 277 |
| Unchanged parent | +0.00516 | 0.50438 | 23 |
| Null 557 | −0.00517 | 0.51482 | 12 |
| Null 563 | −0.00753 | 0.51721 | 19 |
| Full 557 | +0.20603 | 0.33242 | 196 |
| Full 563 | +0.21382 | 0.32999 | 198 |

Full supervision moved mean I to **+0.20993** vs **−0.00635** under null. Mean absolute distance fell to **0.33121** vs **0.51601**. The change is clear in the artificial construction but did not improve the primary real-sentence metric. A learned response to this template could be a shortcut. Original source clauses can be fragments or about different films. Words such as “although” need not play the same role in authentic sentences. No human labels were transferred to the recombinations. Any inherited screen-eligibility flags in diagnostic records have no post-fit selection role.

The later natural-sentence analysis used a subset of 112 reused development items. This was an exploratory attempt to interpret the result, not a new validation population. Across all four training arms the historical ledger counted 1,136 updates and 444.66 charged seconds.

All four arms used the same three-block parent with random-initialized lineage, pretrained WordPiece vocabulary and inherited SST-2 teacher knowledge. The pretrained DistilBERT teacher supplied the same stored 4,532 training responses in both conditions. Each pass used the same 1,133 sets of four synthetic views plus 5,479 authentic gold training roots, excluding the 568 source roots for the reserved pairs. Only the target for the fourth orthogonal component changed: full interaction vs zero. The control encourages zero interaction and can alter target feasibility. Its gradients need not be as strong as the treatment's. No teacher or lexical add-on runs at student inference.

The token table stayed frozen. All 284 task traces and rates matched within each pair. The gradient norm exceeded one on 432/568 full updates vs 207/568 null updates. This is a possible optimization difference, not an identified cause. Each arm used four passes and a terminal-only endpoint. No model was chosen by the post-hoc slice.

## 33. Measuring shared drift before changing the parent

**27 Dec · 14:14–14:19 integration window UTC · Parameter geometry only.** The interaction and ablated arms both lost accuracy relative to their starting point. The post hoc geometry analysis decomposed their movement into a common component and a difference. The calculation used existing parameters, not a new forward pass. A direction can be reproducible across training shuffles yet detrimental on ordinary sentences.

**Evidence:** [PR51](https://github.com/maxxie114/sentiment-transformer-experiment/pull/51) · [experiments/clause_interaction_v1/geometry/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/README.md) · `sst-clause-geometry-v1.zip`

**The two training shuffles produced a similar full-minus-null parameter change (cosine 0.876). The change common to all four arms accounted for 76.73% of their mean squared displacement from the parent.** Those are findings about parameters, not accuracy or explanations for the earlier loss on SST. No model was run forward, modified, trained or evaluated in this audit.

For each shuffle, let T and N be the full and null displacements from `old-l2sp-461`. Measure their midpoint C and full difference D = T − N. Decompose all four displacements into the grand mean G, shuffle S, common half-contrast A and target-by-shuffle interaction X. The shares below divide each component's squared norm by the mean squared distance from the parent. They sum to 100% before rounding. They are **not** percentages of predictive performance explained.

| Update | G | S | A | X | Cosine of D across shuffles | Cosine of C across shuffles |
|---:|---:|---:|---:|---:|---:|---:|
| 71 | 85.51% | 9.48% | 4.49% | 0.53% | 0.791 | 0.800 |
| 142 | 78.68% | 6.73% | 13.52% | 1.06% | 0.855 | 0.843 |
| 213 | 76.87% | 5.25% | 16.73% | 1.16% | 0.871 | 0.872 |
| **284** | **76.73%** | **4.80%** | **17.32%** | **1.14%** | **0.876** | **0.882** |

At the terminal step the two D lengths were 3.4565 and 3.4050; the C lengths were 3.6325 and 3.5767. The within-shuffle cosines of C and D were 0.211 and 0.218. The pooled G and A had cosine **0.2155**. Removing the projection of A onto G would retain **95.36% of A's squared length**. This is an arithmetic projection, not a new checkpoint or prediction. The value of A cannot isolate semantic knowledge from the optimizer, clipping, loss scale and other consequences of changed training targets.

## 34. Subtracting the common motion did not beat the parent

**27 Dec · 14:17 design; 14:19 result UTC · Model arithmetic and reused SST dev.** This was a controlled attempt to keep the learned difference while discarding movement shared by the full and null updates. It did not retrain either endpoint. The comparison that could have justified continuing was the positive direction against the unchanged parent. Comparing only with the already degraded full-interaction arm would have set a lower bar after seeing the data.

**Evidence:** [PR52](https://github.com/maxxie114/sentiment-transformer-experiment/pull/52) · `experiments/clause_interaction_v1/center-prefit/` · `center-results/README.md` · `sst-clause-center-results-v1.zip`

Let P be the untouched `old-l2sp-461` parent, T the full-interaction continuation and N the zero-interaction continuation for one shuffle. The positive direction **P + (T − N)/2** and negative sign control **P − (T − N)/2** have the same parameter separation as T and N, but midpoint P. This subtracts each trained pair's common displacement, not a grand average or a projection. Only final step 284 was used. No training, coefficient sweep, layer selection, threshold tuning or optimizer reset. Each endpoint is one standalone three-block Transformer with a random-initialization lineage, a pretrained WordPiece vocabulary and inherited supervision from the pretrained SST-2 DistilBERT teacher. No teacher is required at inference.

| Model | Correct, shuffle 557 | Correct, shuffle 563 | Mean accuracy | Mean log loss |
|---|---:|---:|---:|---:|
| Untouched parent P | 727/872 | Same model | **83.37%** | 0.56862 |
| Positive direction | 724/872 | 722/872 | 82.91% | 0.59395 |
| Negative direction | 722/872 | 725/872 | 82.97% | 0.54156 |
| Earlier full T | 712/872 | 708/872 | 81.42% | 0.55517 |
| Earlier null N | 713/872 | 713/872 | 81.77% | 0.47993 |

All four new models fell short of P. In the primary contrast, 557 corrected 7 and lost 10; 563 corrected 6 and lost 11. Only 19 distinct sentences changed correctness for either shuffle. Five improved in both and ten worsened in both. The parent decisions are reused, not independent observations per shuffle.

| Contrast | Fixed / lost | Mean Δ pp | SD pp | Locked descriptive 95% interval pp | Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Positive − P** | **13 / 21** | **−0.459** | **0.162** | **[−1.376, +0.401]** | **+0.02533** |
| Negative − P | 14 / 21 | −0.401 | 0.243 | [−1.319, +0.459] | −0.02706 |
| Positive − negative | 34 / 35 | −0.057 | 0.405 | [−1.319, +1.147] | +0.05239 |
| Positive − T | 66 / 40 | +1.491 | 0.162 | [−0.057, +3.039] | +0.03877 |
| Negative − N | 74 / 53 | +1.204 | 0.243 | [−0.516, +2.924] | +0.06163 |

The positive contrast recovered some of the lost performance relative to full transfer but did not beat the unmodified parent. Moving in the opposite direction lowered loss further without winning on accuracy. Preserving the sign of a synthetic effect was insufficient to justify searching more coefficients on the same dev data.

**Decision rule for the synthetic and natural comparisons:** both positive-direction accuracies better than P — no; positive mean log loss no worse than P — no; positive mean distance to teacher I smaller than P — yes. All three were required. This branch is closed. Any inherited screen flags inside the per-model diagnostic JSON are not selection criteria for this study.

<a id="part-vii-rethinking-validation"></a>

# Part VII. Rethinking validation

The development experiments repeatedly produced small, inconsistent changes. The most useful change in research design was to stop asking which of many nearby endpoints led by a few dev sentences and instead ask what information made a validation task easy. The next studies used historical **training roots as queries**. Neither the official test nor the earlier 864-root selection split served as their evaluation set. A newly fitted model on such folds is a real trained model; a fold accuracy is still not an independent SST test.

### Three different boundaries

1. **Exact-input exclusion** withholds the sentence as a whole. It can leave highly informative labeled constituents available.
2. **Targeted removal with matched replacements** removes certain related phrases and withholds other phrases of matched length and polarity in the comparison. It estimates the consequence of a particular exposure policy, not complete source independence.
3. **Whole-component allocation** keeps all inputs linked under a specified graph together. This reduces direct and transitive contact as defined, but changes the fitting sample and does not guarantee independence by review, author, paraphrase or film.

The project progressed through these three boundaries. Applying the last definition to the first experiment after the fact changes the question and cannot turn the original result into a protocol violation by itself.

## 35. How much did a sparse probe gain from familiar phrases?

**27 Dec · 14:21 analysis; 14:26 integration record UTC · Training-fold sparse diagnostic.** Before committing CPU time to paired Transformer fits, the project used a faster lexical model to check the direction of the effect. The key control was equal fit size and matching on phrase length and label. Otherwise a simple difference in available supervision could be mistaken for the benefit of matching the query.

**Evidence:** [PR53](https://github.com/maxxie114/sentiment-transformer-experiment/pull/53) · [experiments/training_span_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/README.md) · `span_probe.py` · `aggregate.json`

A non-root phrase is exposed when its complete sequence of at least four content WordPieces occurs as a contiguous span in any root assigned to the current query fold. **5,774/6,047 roots (95.49%)** contain such a span. This does not establish common tree ancestry, and some phrases may be generic. After removing exact duplicate non-root sequences, no complete root was duplicated in the phrase pool.

| Fit policy | Correct / 6,047 | Training-fold agreement | Signed-score MSE |
|---|---:|---:|---:|
| Remove matched unrelated-to-query-span rows (`placebo`) | 4,721 | 78.07% | 0.70118 |
| Remove exactly matched exposed rows (`matched_block`) | 4,547 | 75.19% | 0.73747 |
| Keep all expansion rows (`all`) | 4,706 | 77.82% | 0.70492 |
| Remove all exposed expansion rows (`purged`) | 4,546 | 75.18% | 0.73747 |

“Unrelated” in this table means **no exact qualifying containment match**, not proven semantic or review independence. Each matched pair removes one non-root training row per condition with the same original training-phrase label and exact token length. Query-root labels play no role in matching or fold construction. Source identities, lexical difficulty and resulting feature variance can still differ. The same relative penalty rule is used for each fit, not an identical absolute penalty.

- **Primary, placebo − matched block:** 206 correct only under placebo, 32 correct only under matched blocking. Net +174/6,047 = **+2.8775 pp**.
- **Secondary, all − purged:** 180 correct only with all rows, 20 only with purging. Net +160/6,047 = **+2.6459 pp**.
- The prior root-only count result, reused without refitting, was 4,506/6,047 (74.52%). All-exposure purging still leaves 40 more correct decisions (+0.66 pp) than that reference. This is unpaired context only. It is not a causal breakdown of the effect of expansion.

| Fold | Query roots | Roots with a span | Exposed non-roots | Matched drops per arm | Placebo correct | Blocked correct | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 1,128 | 8,172 | 8,172 | 907 | 869 | +38 |
| 1 | 1,244 | 1,180 | 8,248 | 8,246 | 983 | 950 | +33 |
| 2 | 1,205 | 1,155 | 7,780 | 7,778 | 936 | 909 | +27 |
| 3 | 1,209 | 1,153 | 8,037 | 8,036 | 929 | 893 | +36 |
| 4 | 1,214 | 1,158 | 8,133 | 8,132 | 966 | 926 | +40 |

40,364 of 40,370 **fold–phrase incidences** matched exactly. The same non-root can occur in different fold exposures, so these are not unique phrases. The matched and purged policies were identical in fold 0; their predictions were reused by fit-index digest. Overlapping training folds are not independent replications. No threshold search or significance claim.

The initial implementation stopped before completing the first fold because the penalty cross-check treated repeated WordPiece positions as distinct matrix coordinates. On a synthetic example the stored-entry sum of squares was 3 while the count matrix's squared norm was 5. Coalescing repeated IDs restores the intended multiplicities. Two specific regression tests now cover this case. The design, strata and thresholds did not change. No result from the failed run entered the comparison. The original script and log are retained privately.

## 36. A 10.31-point difference in a compact Transformer

**27 Dec · 14:26 design; training ended 14:43; result 14:44 UTC · Five training folds × two starts, not official SST.** The pre-fit time calculation initially counted one seed instead of two. It was corrected before fitting. The executed design produced **20 models, 23,776 optimizer updates and 40 saved states**. The verification account checked 11,888 matched update positions. This compact student was not a continuation of the width-256 distilled model. It had a 32-dimensional lexical table projected to 64 dimensions, two encoder blocks, four heads, and a 64-position cap. It inherited the WordPiece vocabulary but did not use pretrained neural targets for these runs.

**Evidence:** [PR54](https://github.com/maxxie114/sentiment-transformer-experiment/pull/54), [PR55](https://github.com/maxxie114/sentiment-transformer-experiment/pull/55) · `experiments/training_span_transformer_v1/prefit/` · `results-v1/README.md` · `span-net/net_core.py`

**When matching phrases were retained, the compact Transformer agreed with 90.90% of omitted training-root labels. With the matched phrases blocked, agreement fell to 80.59%. This is not a 90% SST benchmark result.** The same direction appeared in all ten paired fits. The official development set, historical internal roots and original SST, IMDb and Yelp tests were not evaluated. No new model qualifies for release.

| Training policy | Correct decisions / 12,094 | Agreement | Mean log loss |
|---|---:|---:|---:|
| Retain matching phrases (`placebo`) | 10,994 | 90.90% | 0.25456 |
| Block matched phrases (`matched_block`) | 9,747 | 80.59% | 0.52079 |
| **Retained − blocked** | **+1,247** | **+10.311 pp** | **−0.26623** |

The locked fold-stratified paired 95% interval was **[+9.501, +11.129] percentage points**. The reported denominator is 6,047 distinct training roots each predicted once per seed per policy, not 12,094 independent sentences. Retention gave 1,510 correct-only decisions against 263 correct only with blocking. It helped on both starts for 459 roots and hurt on both for 48. On 18 roots the effects opposed one another. The remaining roots either changed on just one start or had unchanged correctness.

| Seed | Blocked correct / 6,047 | Retained correct / 6,047 | Retained-only / blocked-only | Difference |
|---|---:|---:|---:|---:|
| 601 | 4,872 | 5,497 | 756 / 131 | +10.336 pp |
| 607 | 4,875 | 5,497 | 754 / 132 | +10.286 pp |

| Fold | Query roots | Blocked correct, 601 / 607 | Retained correct, 601 / 607 | Mean Δ pp |
|---|---:|---:|---:|---:|
| 0 | 1,175 | 911 / 933 | 1,065 / 1,068 | +12.298 |
| 1 | 1,244 | 989 / 991 | 1,132 / 1,132 | +11.415 |
| 2 | 1,205 | 986 / 966 | 1,095 / 1,092 | +9.751 |
| 3 | 1,209 | 975 / 972 | 1,091 / 1,091 | +9.719 |
| 4 | 1,214 | 1,011 / 1,013 | 1,114 / 1,114 | +8.402 |

### Post-hoc: does the gap vary with the amount of text shared?

For each query root, take the longest complete training phrase **present only in the retained condition** and divide its length by the root’s capped content length. Special boundary tokens are excluded. No phrase is counted just because an unrelated word is shared. This grouping was chosen after seeing the primary result. It uses saved decisions, not another model pass.

| Longest exchanged span / root | Roots | Blocked | Retained | Δ pp | Retained-only / blocked-only |
|---|---:|---:|---:|---:|---:|
| No qualifying exchanged span | 273 | 83.88% | 82.97% | −0.92 | 20 / 25 |
| Above 0, below 50% | 497 | 79.07% | 82.39% | +3.32 | 78 / 45 |
| 50% to below 90% | 3,001 | 80.14% | 89.39% | +9.25 | 704 / 149 |
| At least 90% | 2,276 | 81.13% | 95.72% | +14.59 | 708 / 44 |

The largest observed difference was in roots with almost all their text available as a labeled phrase. The small no-span group went in the opposite direction. This is a useful warning, not a causal dose–response estimate: groups differ in sentence length, lexical coverage, difficulty, annotation and potentially other ways. A phrase match does not establish tree ancestry or guarantee that its label equals the whole sentence's.

- **Original training data only.** The earlier sparse audit, PR53 assigned five folds by a deterministic digest of sorted content WordPiece IDs. The same 6,047 training roots and 60,163 distinct non-root sequences are used here. All ten training-index digests matched. The inherited training cache had previously excluded exact known overlaps; no separate evaluation inputs were accessed for this trial.
- **Exposure definition.** A complete non-root of at least four WordPieces appears contiguously within an omitted root. 5,774 of 6,047 roots contained a qualifying span. Across folds, 40,364 of 40,370 exposed fold–phrase incidences could be paired exactly with non-exposed rows. Six unmatched incidences remained in both conditions. Blocking was extensive, not absolute. The query text determines the diagnostic intervention; its label cannot determine training matches. Each withheld root is fit data only in the other folds, with each fit starting afresh.
- **Student.** The locked implementation, PR54 adds a two-block 64-wide, four-head Transformer with a learned 32→64 lexical projection, 1,062,786 parameters. It inherits pretrained WordPiece tokenization, **not** prior neural weights or teacher supervision. Four full passes, batch size 192, no early stopping. Within each pair the initial state, all training slot labels and lengths, masks, schedules and stochastic streams match. The intentionally exchanged input text differs. This is an internal diagnostic, not a replacement for the prior 9.61M-parameter deployment model.
- **Interpretation.** The earlier sparse count model showed +2.8775 pp under the same exposure contrast. The new gap is larger. This is not an isolated architectural effect: the learners and optimization differ. The measured gap does not quantify bias in any other historical model or prove contamination of the official benchmark. Do not subtract it from a dev/test score or use it as a model-improvement claim.

The measured difference applies to these matched fits. It is not a correction factor to subtract from a previous dev or test result. A retained phrase can provide the right or the wrong polarity cue, which is why the next analysis stratified by agreement.

## 37. The longest exchanged phrase could help or hurt

**27 Dec · 14:51–14:55 UTC · Cached training-fold predictions.** A simple memorization account would predict that retaining the phrase pulls decisions toward its own label, whether or not that label is right for the complete sentence. The audit selected a phrase without consulting its polarity to break ties. Only after that selection did it compare agreement and disagreement. This is a stratified diagnostic of an existing experiment, not a new randomized assignment of phrase polarity.

**Evidence:** [PR56](https://github.com/maxxie114/sentiment-transformer-experiment/pull/56) · [experiments/training_span_transformer_v1/polarity-audit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md) · `aggregate.json` · `checked.json`

Across the 5,774 training roots with a qualifying exchanged phrase, agreement **with the phrase label itself** rose from 9,195/11,548 (79.62%) when blocked to 10,639/11,548 (92.13%) when retained. That is +12.50 points, with 1,586 decisions switching toward the phrase and 142 away. The mean softmax score assigned to that label rose by 11.65 points. This comparison uses the selected phrase as the reference, not the root answer. It is not a measure of sentence accuracy.

The selected phrase and whole-sentence labels agreed on **5,373/5,774 roots (93.06%)**. That high agreement explains why moving toward a phrase label can improve the overall internal score while harming the contrasting cases. It describes an annotation relationship, not a model achievement.

We fixed the analysis rules after the earlier results were known, before computing these tables. For the strict analysis, take the distinct longest exchanged phrases. If they all have the same polarity, classify it as agreeing or conflicting with the complete sentence's label. The mixed-tie group fell below the 30-root reporting minimum, so we withhold its size and outcomes and coarsen the other strict groups as planned. Among roughly 5,400 agreeing roots, agreement rose **about 13 points**, and the mean score assigned to the sentence label rose about 12 points. Among roughly 400 conflicting roots, these changes were **about −12 and −11 points**, respectively.

For the exact tables below we use the separate prespecified **label-blind tie rule**: select the smallest salted digest of the longest eligible phrase's token sequence, breaking any digest tie by IDs. This includes every exposed root. The choice does not use either label or a prediction. The sentence label is used only after selection, for the retrospective groups and evaluation.

| Longest selected phrase | Distinct roots | Blocked | Retained | Difference | Retained only / blocked only correct |
|---|---:|---:|---:|---:|---:|
| Same label | 5,373 | 82.27% | 94.82% | +12.54 pp | 1,442 / 94 |
| Opposite label | 401 | 55.86% | 43.89% | −11.97 pp | 48 / 144 |
| No exchanged phrase | 273 | 83.88% | 82.97% | −0.92 pp | 20 / 25 |
| **All training roots** | **6,047** | **80.59%** | **90.90%** | **+10.31 pp** | **1,510 / 263** |

Each root has two starts per policy; cells count root–start decisions, not independent sentences. Contrasts use unrounded rates. The three contributions to the prior net count are **+1,348 − 96 − 5 = +1,247** out of 12,094 paired decisions. The mean softmax score assigned to the correct sentence label changed by +11.72 points for agreeing roots, −10.80 for conflicting roots and −0.89 for roots with no exchanged phrase. These are changes in model outputs, not evidence of calibration.

As a coverage check, on exchanged spans covering 50% to less than 90% of the root, the same-label difference was +11.51 pp and the opposite-label difference was −15.48 pp. The direction was not confined to the near-complete overlaps.

The effect is consistent with predictions shifting toward exposed phrase polarity, but it does not establish literal memorization. The two fits differ in thousands of phrases at once. Even the no-span subset can change because training examples elsewhere changed. Agreement with the phrase is algebraically related to agreement with the sentence for binary labels; it is a different reference, not independent confirmation. The prior paired fits share training data, and the exposure question was chosen after inspecting earlier results. No new significance test, best-case selection or selection of weights was performed.

## 38. Spelling features and the importance of a second comparator

**27 Dec · 14:55 report UTC · Training-root lexical diagnostic.** The spelling study asked whether related token strings supply useful information beyond counts, not whether arbitrary features can make predictions worse. The distinction between real versus rotated features and real versus no additional features became the template for several later three-way decisions.

**Evidence:** [PR57](https://github.com/maxxie114/sentiment-transformer-experiment/pull/57) · [experiments/training_spelling_screen_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/README.md) · `aggregate.json`

**Stop this feature proposal.** Genuine spelling features gave 42 more correct training-root decisions than a matched rotation, but only **2 more out of 6,047** than the archived count-only model. The fixed decision rule required at least 31 more than each comparator. Comparing only with the weaker rotated control would overstate the case for a Transformer trial.

| Representation | Correct / 6,047 | Agreement | Signed-score MSE |
|---|---:|---:|---:|
| WordPiece identity and actual character trigrams | 4,548 | 75.21% | 0.72876 |
| WordPiece identity and rotated character trigrams | 4,506 | 74.52% | 0.74879 |
| Archived WordPiece counts only, same exclusions | 4,546 | 75.18% | 0.73747 |

**Primary:** real minus rotated +0.695 percentage points: 328 correct only under the actual spelling map, 286 only under the rotated map. **Secondary:** real minus ordinary identity counts +0.033 pp. That is a net difference in totals, not necessarily two individual switches. Only the previous count aggregate is available here; no claim about its paired switches is made.

On the 1,789 roots containing at least one eligible ID absent from that fold’s fit set, real versus rotated gave **1,321 vs 1,306**, +0.84 pp (103 gains, 88 losses). On the other 4,258 it gave **3,227 vs 3,200**, +0.63 pp (225 gains, 198 losses). These are descriptive slices. They do not establish that spelling resolves unfamiliar words, and there is no archived count-only result for either slice.

### What was controlled

1. Reconstruct the exact five **`purged`** training memberships from PR53 and its verified archive. Omit each complete query root and remove every distinct non-root input of at least four content WordPieces found contiguously inside a query root. This includes the six unmatched fold–phrase incidences retained in the earlier matched comparison. Removal depends on input content, not query sentiment. Two independent membership algorithms and all five fit-index digests agreed. The rule is not full review or source-tree separation; shorter overlaps and related text can remain.
2. Retain unmodified token identities for ineligible entries. On each eligible ID split unit squared norm equally between its unique identity and the normalized bag of distinct boundary-marked character trigrams. The vocabulary provides **25,652** eligible entries and **6,005** distinct trigrams. For the sham, rotate only the spelling component within 38 exact groups defined by initial/continuation role, letter length and number of distinct trigrams. Five singleton groups cannot move. This preserves sparsity and norms, but not frequency-weighted co-occurrence or the resulting training penalty. The segmentation vocabulary is fixed, not built from the withheld folds.
3. Use PR53’s training-centered ridge rule with the same intercept, length scaling, regularization rule and strict sign prediction in every new fit. The fully purged count reference (4,546) comes from the saved PR53 result, not the 4,506 root-only reference in an earlier readout. The new rotated condition also happened to produce 4,506; they are different experiments.

## 39. Can dense phrase families be downweighted?

**27 Dec · 14:58 pre-fit; 15:01 result UTC · Fold 0 only, student reweighting.** The first fold had a special property under the existing removal procedure: the control had removed every qualifying match in that fold. It was an economical place to test reweighting within the remaining fit. The study reused the ordinary comparator and trained new aligned and rotated weights. It was not a five-fold trial, and apparent improvements in family balance or log loss were not substitutes for the fixed accuracy criteria.

**Evidence:** [PR58](https://github.com/maxxie114/sentiment-transformer-experiment/pull/58), [PR59](https://github.com/maxxie114/sentiment-transformer-experiment/pull/59) · `experiments/training_family_weight_v1/prefit/` · `results/README.md`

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

- Fold 0 was the only PR54 matched-block fold with exactly the PR53 fully purged training membership. No qualifying contained phrase remained from the omitted roots. This does not exclude shorter overlaps, related reviews or alternative segmentation, and it is not proof of tree-disjointness. The earlier outcomes were already known. Limited storage constrained this to a one-fold pilot.
- All three methods used 56,863 fit examples, including 4,872 complete training roots. A non-root sequence of at least four content WordPieces counted as eligible if it occurred in exactly one fit root. This is a containment proxy; ancestry is not assumed. The active treatment assigned eligible phrases inverse-square-root weights by the number of eligible phrases in their family and normalized them to mean one within training label × exact length. Only fit examples and their own labels entered weighting. The sham rotated those weights deterministically within each stratum. The complete weight distribution per stratum stayed fixed; the mapping to rows changed. Root weights and all ineligible examples stayed at one.
- There were 31,577 eligible phrases and 4,626 nonempty families across 110 strata. Between intact and rotated assignments 29,292 weights differed. The coefficient of variation of total **eligible phrase weight per family** fell from 0.612 under uniform weighting to 0.351 under intact weighting, versus 0.628 under rotation. This confirms the intended redistribution, not similar gradient magnitudes or better generalization. Batch weight sums can differ. Weighting was applied before averaging over the number of batch examples, not divided by the weight sum.
- Four new random-initialization Transformers used the original fixed two starts, two blocks, 64-wide hidden representations and 1,062,786 parameters. They inherited the pretrained WordPiece vocabulary only, **no pretrained weights or teacher targets**. Masks, labels, learning rates, epoch ordering and dropout randomness matched the two previous uniform fits. The uniform endpoints used the framework's mean reduction; minor numerical differences from averaging a vector of weighted losses cannot be ruled out. They were not retrained or run again.

The four new fits involved 4,752 optimizer updates and 12 closed reservations. Both starts lost to rotation. This was a stopped pilot, not an estimate over all five folds.

## 40. What could a future 90% result mean?

**27 Dec · 15:07–15:13 UTC · Statistical planning only.** As the training proxy approached or exceeded some attractive thresholds, a separate planning exercise made the reporting standard explicit. The exact bound below is for a specified independent experiment. It is not a new score, a post hoc requirement imposed on the 1,821 original sentences, or a reason to call two starts on one example two independent observations.

**Evidence:** [PR60](https://github.com/maxxie114/sentiment-transformer-experiment/pull/60) · [experiments/independent_evidence_planning_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/README.md) · `analysis.json` · `checked.json`

**900 correct out of 1,000 is a 90% observation. It is not a one-sided 95% lower bound of 90%.** For a fixed model and 1,000 genuinely independent binary items, that exact lower bound is **88.30%**. The first count sufficient to reject a population success rate of at most 90% at the one-sided 5% level is **916**. The difference matters when communicating results.

| Independent binary units | Correct for an observed 90% | One-sided 95% lower bound there | Correct for stronger statement | Chance of meeting stronger count if true rate is 92% |
|---|---:|---:|---:|---:|
| 100 | 90 | 83.63% | 96 | 9.03% |
| 250 | 225 | 86.31% | 234 | 21.03% |
| 500 | 450 | 87.51% | 462 | 41.08% |
| 1,000 | 900 | 88.30% | 916 | 70.41% |
| 1,500 | 1,350 | 88.63% | 1,370 | 84.12% |
| 2,000 | 1,800 | 88.83% | 1,823 | 92.37% |

At a hypothetical true rate of 90%, 1,000 independent items give a 52.66% chance of observing at least 900 correct, but a 4.85% chance of at least 916. For any finite independent sample, even zero errors cannot establish perfect population accuracy.

### Why more sentences need not mean more independent evidence

Suppose 1,000 sentences come from 100 independent groups of ten. Within each group, with probability ρ all ten results come from one shared Bernoulli outcome; otherwise all ten are drawn independently. This mathematical illustration has within-group correlation ρ, but it is not an empirical model of movie reviews. The same correlation can arise from other joint laws with different tails.

| ρ | False positive probability at the independent cutoff of 916 when p = 90% | Critical count under this exact group law | Power at p = 92% under that count |
|---|---:|---:|---:|
| 0 | 4.85% | 916 | 70.41% |
| 0.10 | 11.05% | 921 | 51.08% |
| 0.30 | 20.29% | 929 | 32.31% |
| 1 | 32.09% | 960 | 9.03% |

Only attainable success counts are reported. With perfect dependence, 960 corresponds to 96 of 100 independent groups, not 960 independent events. Do not transplant these illustrative thresholds into real reviews. Unequal groups, shared films, authors, outlets and sampling probabilities need a defensible design and prespecified grouped analysis. Variance-equivalent sample counts in the JSON illustrate precision only, not a replacement binomial sample size.

The contemplated evaluation required an approved population, sampling rule, clear rights, overlap and group definitions, independent votes, a fixed sample size and a single committed candidate. A paired comparison with v0.5.0 would address a relative difference, not an absolute 90% floor. No observations were collected for this planning calculation.

## 41. A zero-start shared lexical basis

**27 Dec · 15:09 design; 15:13:44 training end; 15:15 result UTC · Fold 0 only, compact Transformer.** Sharing information between related token types might help rare ones. Starting the additional pathway at zero made the initial behavior easier to compare. The rotated version controlled some of the extra machinery, but it proved a poor stand-in for the production alternative of doing nothing. This is why the decision rule had required both comparisons from the outset.

**Evidence:** [PR61](https://github.com/maxxie114/sentiment-transformer-experiment/pull/61), [PR62](https://github.com/maxxie114/sentiment-transformer-experiment/pull/62) · `experiments/lexical_basis_v1/prefit/` · `results/README.md`

| Training method | Seed 601 correct | Seed 607 correct | Pooled correct / 2,350 | Agreement | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical sharing | 914 | 937 | 1,851 | 78.766% | 0.55598 |
| Rotated lexical sharing | 885 | 912 | 1,797 | 76.468% | 0.61078 |
| Ordinary student, cached control | 911 | 933 | 1,844 | 78.468% | 0.58080 |

| Contrast (left − right) | Correct only on left / right | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 159 / 105 | +2.298 pp | [+0.809, +3.787] | −0.05480 |
| Aligned − ordinary | 131 / 124 | +0.298 pp | [−1.149, +1.745] | −0.02483 |
| Rotated − ordinary | 98 / 145 | −2.000 pp | [−3.404, −0.596] | +0.02997 |

The aligned student surpassed both alternatives on both starts and reduced pooled log loss relative to both. Those two conditions passed. Its agreement improvement over ordinary training was below 2.0 percentage points, so the minimum-effect condition failed. This does not prove there is no effect. No rank, scale, seed or permutation tuning follows from this screen.

Each compact Transformer began at exactly the existing random student weights. Its train-time token lookup was `E[i] + Z[i]A`: a trainable token vector plus a shared correction. A began as a zero matrix, so the effective student at step zero was identical across conditions. Z contained the fixed, centered, row-normalized input vocabulary from the pretrained SST-2 DistilBERT teacher. The matched control permuted these same rows among IDs in the same fit-frequency and WordPiece-continuation strata. The permutation moved all 30,418 eligible IDs across 29 strata. Training used ordinary smoothed classification loss, not sentence-level teacher labels or the preceding family weights. Both arms had 1,087,362 trainable parameters during learning. Shared updates allow gradients from one token to affect other tokens. The control matches the feature multiset, not the training geometry or word meanings.

Each final correction was merged into the student token table. Reconstruction checked all 30,522 rows per model against a separate float64 calculation (maximum absolute error <1.85 × 10⁻⁷), including exact preservation of rows 0–103. All four resulting standalone student identities were sealed together **before** query scoring. The scorer rebuilt those exact tables, loaded the original 1,062,786-parameter architecture strictly, and used that model alone. Neither teacher vectors nor the extra trainable matrix are needed by this folded model at prediction time. The offline reconstruction of the folded weights does require the pinned basis. No weights are published.

The post hoc analysis found −1 net correct versus ordinary on the 346 roots with at least one absent content ID and +8 on the 829 roots with every ID seen. This was not evidence that the proposed mechanism primarily repaired missing vocabulary.

<a id="part-viii-teaching-a-compact-model"></a>

# Part VIII. Teaching a compact model

The next branch used a different notion of “teacher.” Earlier it meant a pretrained neural model already fine-tuned on SST-2, or sometimes an already trained student used as an anchor. Here it meant a small supervised **lexical classifier newly fitted on authorized training inputs**. There was no need to copy its coefficients into the Transformer or deploy an ensemble. The feasibility question was whether both methods made sufficiently different errors, followed by the harder question of whether a standalone student could learn from that difference.

## 42. Lexical complementarity preceded transfer

**27 Dec · 15:21–15:26 UTC · Sparse fits and cached students on omitted training roots.** A fixed probability average is a diagnostic of available complementarity, not a solution to a standalone-inference requirement. The count-based models and the Transformer saw matched training rows in the principal comparison. The full-purge sensitivity fits were a different population of fits. The combined study reported 18 fits; do not treat all 18 as different nominated endpoints.

**Evidence:** [PR63](https://github.com/maxxie114/sentiment-transformer-experiment/pull/63) · `experiments/training_lexical_complement_v1/prefit/` · `results/README.md` · `nb-complement/linear.py`

| Method | Correct / decisions | Agreement | Mean log loss |
|---|---:|---:|---:|
| Cached compact student | 9,747 / 12,094 | 80.594% | 0.52079 |
| Plain lexical classifier | 5,066 / 6,047 | 83.777% | 0.38152 |
| Log-count-ratio lexical classifier | 5,068 / 6,047 | 83.810% | 0.37065 |
| Student + plain, equal weights | 9,979 / 12,094 | 82.512% | 0.37984 |
| Student + ratio, equal weights | 10,008 / 12,094 | 82.752% | 0.37842 |

Each lexical classifier predicts once per root. The student and each average have two decisions per root, one per start. The same lexical probability enters each average. No pooling across starts. For lexical-versus-student switches, the one lexical decision is compared to each student separately; it is not a second independent lexical fit.

| Left minus right | Left-only / right-only correct | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Ratio average − student (primary)** | 395 / 134 | +2.158 pp | [+1.745, +2.563] | −0.14237 |
| Ratio lexical − plain lexical | 261 / 259 | +0.033 pp | [−0.695, +0.777] | −0.01088 |
| Plain average − student | 328 / 96 | +1.918 pp | [+1.563, +2.274] | −0.14094 |
| Ratio average − plain average | 171 / 142 | +0.240 pp | [−0.074, +0.562] | −0.00142 |
| Ratio lexical − student | 1,032 / 643 | +3.216 pp | [+2.365, +4.076] | −0.15014 |
| Plain lexical − student | 1,065 / 680 | +3.183 pp | [+2.315, +4.068] | −0.13926 |

The ratio probability average improved on the student at both starts and in all five folds. As a practical classifier the lexical model alone did better than the average. This is why the next step in the chronology was not to rename the blend a Transformer.

### Residual-overlap sensitivity

The primary comparison uses exactly the PR55 `matched_block` memberships. These remove 40,364 of 40,370 fold–phrase incidences: exact contained non-root inputs of at least four content WordPieces. The six unmatched incidences are distributed 0, 2, 2, 1, 1. Using the PR53 complete purge **on the lexical side only** yielded 5,069/6,047 for ratio and 5,066/6,047 for plain. The ratio average changed three decisions, reaching 10,011/12,094 and **+2.183 pp** versus the same student [+1.769, +2.588]. The plain average changed one, reaching 9,980/12,094. Fold zero was reused by fit-index digest rather than refit.

All required conditions passed: at least +1.00 pp, positive direction on both starts and at least four folds (observed five), lower log loss, more correct than the plain average, and positive lexical-side purge sensitivity. Passing this heuristic is not a statistical decision about deployment. The most useful follow-up is a prospectively controlled **single-student transfer** test against both ordinary training and a matched sham. Auxiliary targets must be built from permitted fit data only, never from an omitted root's true label or a model that trained on it. Do not use any inference-time blend in the student evaluation.

## 43. First nested distillation from a lexical teacher

**27 Dec · 15:29 design; 15:34 result UTC · Five inner lexical teachers; one outer training fold.** If a teacher predicts examples it trained on, a student may inherit little more than an encoded answer key. Cross-fitting withholds the receiving group from the teacher used to predict it. The pilot nested this inside the outer study fit: each training row could receive an out-of-group soft probability, while the outer query remained outside both the teacher and the student fit. Only the student was needed for inference. The ordinary model and the rotated-target arm answered two different counterfactual questions.

**Evidence:** [PR64](https://github.com/maxxie114/sentiment-transformer-experiment/pull/64), [PR65](https://github.com/maxxie114/sentiment-transformer-experiment/pull/65) · `experiments/nested_lexical_student_v1/prefit/` · `results/README.md` · `nested-student/components.py` · `nested-student/transfer.py`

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

The aligned condition gained 24 and 12 correct decisions against rotation, and 28 and 16 against ordinary training. The pre-fit rule required a strict gain over both alternatives on both starts, at least 24 net correct out of 2,350 over each in aggregate, and no worse pooled log loss. The observed net gains were 36 and 44. The rotated comparison also reduced loss relative to ordinary training; the full reduction cannot be attributed to sentence-specific alignment alone.

The intervals are percentile descriptions from 20,000 paired draws of roots with replacement, retaining both starts and all policies together (NumPy default RNG 20270109). Independent numerical convolution of the joint changes gave the same endpoints except for the primary upper limit, one net decision higher (+2.894 rather than +2.851 pp). The prespecified seeded interval is reported. These intervals condition on these particular fits and roots: they do not incorporate variation across folds, training runs, related reviews or prior adaptive research. Both gains describe a pilot, not a population guarantee.

### How the training signal was isolated

1. **Outer exclusion.** Use the original PR54 student roster for fold 0. It was the sole matched-block roster identical to the PR53 complete containment purge. The 56,863 fit examples exclude all 1,175 query roots and all qualifying contained non-roots. Example order, lengths and labels are fixed. Query content had been used only to form the outer exclusion. No query labels or prior outer model scores were used as training targets.
2. **Nested supervision.** Reusing lexical margins from previous outer folds could import information from the current evaluation fold. Instead, group the actual fit rows by transitive links: one complete input with at least four content WordPieces occurring within another, or identical sorted content multisets. Independent trie/slice and graph/union-find implementations agreed. The 146,750 directed containment links and 26 bag links yielded 18,611 components, largest 182 rows. These are exact token rules, not proof of common ancestry. Shorter spans, paraphrases and shared reviews can remain.
3. **Fresh fits.** Assign whole components to five balanced inner folds. For each, fit the fixed log-count-ratio logistic learner on the other four with a new fit-only unigram and ordered-bigram vocabulary. Each soft target therefore comes from a learner that saw neither that row nor another member of its identified component. No teacher was trained on the outer query roots. Each of the 56,863 fit rows got exactly one probability. Two solvers agreed on all hard signs, maximum absolute margin difference below 1.61 × 10⁻⁶. In a synthetic regression test, flipping a held inner fold’s labels left that fold’s aligned scores bitwise unchanged.
4. **Matched assignment.** The positive target was `0.65 × (0.965 y + 0.0175) + 0.35 × p`, for binary training label `y` and inner lexical probability `p`. The control rotated `p` within the same inner fold, root/phrase role, exact length and training label. It preserved each stratum's probability multiset and the exclusion of the receiving row. Across 1,066 strata, 56,758 slots changed probability by more than 10⁻⁵; mean absolute change was 0.24055. 97 singleton strata were immovable. Alignment changes which example receives which confidence, not the overall soft-target distribution in a stratum. Batch effects and correlated text remain possible.
5. **Single-model scoring.** All four fresh students started from the original two pristine random draws. Initial identities, four training passes, minibatches and the midpoint and terminal mask, label, learning-rate and dropout traces matched the archived unweighted controls. Target commitments were checked separately. No family weighting, spelling feature, teacher embedding or lexical side-channel was used. All four endpoints were jointly frozen before scoring, and the two old controls were read from their original receipts, never rerun.

Five lexical fits took 23.14 summed wall seconds. The four new students completed 4,752 updates and 12 reservations. The readout checked 4,700 new and 2,350 cached decisions. These are counts of decisions, not counts of independently sampled sentences.

## 44. Replication on the other four folds

**27 Dec · 15:38 changeover; 16:09 outcome; 16:11 delivery UTC · Four omitted training cohorts, two starts each.** This was the most consistent positive result of the late compact-student program. It is important to keep its denominator intact. Fold 0, which had generated the decision to continue, was not added to the four-fold replication statistic. There were **20 fresh inner teachers, 227,770 supervision slots, 24 new students, 28,536 optimizer updates and 72 closed reservations**. The 9,744 decisions per policy were made on 4,872 distinct training roots with two starts. Control predictions were not used to select a preferred start.

**Evidence:** [PR66](https://github.com/maxxie114/sentiment-transformer-experiment/pull/66), [PR67](https://github.com/maxxie114/sentiment-transformer-experiment/pull/67) · `experiments/nested_lexical_replication_v1/prefit/` · `results/README.md` · `nr-code/replicate.py` · `nr-code/rep_eval.py`

Each of the 4,872 distinct training sentences was omitted from the folds that predicted it. Each policy was evaluated at two fixed starts (601 and 607). The denominator of 9,744 counts **paired decisions**, not independent sentences. Each model was scored once on its own query fold.

| Training policy | 601 correct / 4,872 | 607 correct / 4,872 | Total / 9,744 | Accuracy | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical targets | 4,009 | 4,045 | 8,054 | 82.656% | 0.39484 |
| Rotated lexical targets | 3,941 | 3,974 | 7,915 | 81.229% | 0.43719 |
| Ordinary training | 3,952 | 4,001 | 7,953 | 81.619% | 0.49173 |

| Left minus right | Correct only on left / right | Δ accuracy | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 426 / 287 | +1.427 pp | [+0.842, +2.011] | −0.04235 |
| Aligned − ordinary | 384 / 283 | +1.037 pp | [+0.482, +1.580] | −0.09689 |
| Rotated − ordinary | 303 / 341 | −0.390 pp | [−0.903, +0.133] | −0.05454 |

The primary comparison asks whether assigning each row its own lexical probability mattered beyond assigning a different row's probability from the same stratum. The ordinary comparison measures the gain relative to the unmodified recipe. The rotated condition reduced log loss but did not improve accuracy over ordinary training. Some of the loss reduction could reflect the changed target distribution rather than alignment alone. The rotated control is not a competing deployment candidate.

| Outer fold | Roots | Aligned 601 / 607 | Rotated 601 / 607 | Ordinary 601 / 607 | Aligned − rotated | Aligned − ordinary |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 1,005 / 1,019 | 993 / 1,001 | 997 / 1,016 | +1.206 pp | +0.442 pp |
| 2 | 1,205 | 996 / 999 | 975 / 982 | 994 / 979 | +1.577 pp | +0.913 pp |
| 3 | 1,209 | 986 / 1,002 | 963 / 973 | 964 / 989 | +2.151 pp | +1.447 pp |
| 4 | 1,214 | 1,022 / 1,025 | 1,010 / 1,018 | 997 / 1,017 | +0.783 pp | +1.359 pp |

### Prespecified replication decision

| Requirement | Observed | Decision |
|---|---|---|
| More correct at both pooled starts against each control | +68 and +71 vs rotated; +57 and +44 vs ordinary | Pass |
| At least +1.00 pp against each control (98 net decisions) | +139 and +101 | Pass |
| Pooled log loss no worse than either control | Lower than both | Pass |
| Positive in at least three folds against each control | Four of four for both | Pass |

The +1.00 pp criterion concerns the observed pooled change. Both descriptive intervals include improvements below one point. In particular, a gain of 101 rather than 98 is not strong evidence that the underlying improvement necessarily exceeds one point. The next question is whether the intervention generalizes beyond these compact, repeatedly studied training folds. This result alone cannot support a 90% claim.

1. **Fresh outer fits.** Folds 1–4 were used, with 1,175 fold-0 pilot roots excluded from evaluation, not from all training rosters. The pilot was not pooled into the result. The earlier matched-block rosters retained 2, 2, 1 and 1 qualifying phrase incidences. We removed those six before learning, checked each fully purged PR53 membership, then trained fresh ordinary controls on the same slots. There was no historical control inference or reuse of old decisions.
2. **Inner teachers.** The pilot design and ordered-bigram solver were unchanged. Each of the four distinct fit rosters was divided into five new inner folds by connected components of qualifying complete token containment (at least four WordPieces) and equal token multisets. A linear classifier for a given component was fitted entirely on the other inner folds, including its vocabulary and class statistics. An independent span search and graph algorithm checked the partitions. There were 20 inner fits and 227,770 target assignments across the four rosters, not 227,770 independent examples. Both solvers agreed on every hard sign, maximum margin gap below 2.39 × 10⁻⁶.
3. **Target assignment.** For training label `y` and omitted-component lexical probability `p`, the aligned positive target was `0.65 × (0.965 y + 0.0175) + 0.35 × p`. Rotation retained the probability multiset within each inner fold, true training label, root/phrase role and exact length. It reassigned confidence to different examples, without crossing inner folds. A total of 227,345 assignments changed probability by more than 10⁻⁵. Mean absolute change by outer fold ranged from 0.239 to 0.244. The ordinary arm used the original 0.035 label smoothing only. All 20 target sets were sealed before student training. No query label was used to fit a model that predicted that query.
4. **Matched optimization.** The same two pristine starts, model architecture (two blocks, 64-wide, 1,062,786 parameters), four passes, batch schedule and optimizer settings were used. The three policies matched in true labels, example order, lengths, masks, learning rates and dropout streams at every update of each fold–start triplet. Each supervision stream was committed separately. Only the training target changed. At inference each method used the identical plain student class.
5. **Uncertainty.** Twenty thousand paired root resamples with replacement were stratified by outer fold, preserving fold sizes and all starts and policies together (NumPy default RNG 20270110). Paired percentiles were independently checked by a second implementation of the seeded draws. Numerical convolution of the empirical joint changes also reproduced the limits to within one net decision. Use the prespecified seeded limits. These conditional intervals omit retraining variation, overlapping fit datasets, related reviews, repeated method development and selection on the same corpus. The span rule is not proof of tree, author, film or source disjointness. This is not a new rights-cleared human evaluation.

All 24 models were jointly frozen before query prediction. The audit independently checked every one of 29,232 new hard decisions, log losses (maximum float64 discrepancy below 1.12 × 10⁻¹⁶), three contrasts, 20,000 paired draws and the pass/fail criteria. No changes to seed201, v0.5 or the ≥90% independent release requirement.

The archived execution record reported 28,536 updates under one writer with no restart. The full decision audit and the locked result are evidence of a completed internal study, not a fresh benchmark.

### Reading the replication without promoting it

The aligned method added 101 net decisions over the ordinary student. On the actual 9,744-decision denominator, an improvement of one percentage point requires at least 98 decisions. The three-decision margin above that integer cutoff is much smaller than the phrase-exposure effect observed in the earlier, deliberately different comparison. Its direction replicated across the recorded pairs, but it would have been premature to attach the observed percentage to a new production model. There were multiple layers of adaptation: selecting a promising lexical signal, choosing the pilot, and using the pilot to justify the replication. Even a positive paired interval cannot remove those selection effects. Nor can it establish that the feature-ratio formula was the unique reason the student improved.

## 45. A mechanism check: which lexical rule did the student follow?

**27 Dec · 16:15–16:18 UTC · No new fits; analysis of already saved decisions.** The analysis first compared directions of decision changes without using the root labels to decide which classifier was right. Reference-label accuracy was a separate question. Where two plausible teachers agree, a move toward one is almost automatically a move toward the other. Only the disagreement region can distinguish those explanations, and even there association is not intervention.

**Evidence:** [PR68](https://github.com/maxxie114/sentiment-transformer-experiment/pull/68) · [experiments/nested_lexical_proxy_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md) · `aggregate.json` · `summary.json`

The student replication trained a small randomly initialized Transformer with WordPiece segmentation. The **aligned** condition mixed 65% smoothed training label with 35% lexical probability from a classifier that excluded the receiving row’s overlap group. **Rotated** reassigned these probabilities within matched groups, and **ordinary** trained only on smoothed labels. Neither training intervention adds a classifier at inference. The earlier PR63 classifiers both use binary unigrams and ordered bigrams. One scales features by class log-count ratios; the other does not.

These two **proxies** were fitted on each entire purged outer training roster. They were **not** the 20 inner classifiers that generated student targets. They are useful because the exact query order and outer fit membership match the students, not because they are independent or ground truth. We compared only folds 1–4. The pilot contributes no predictions. Each of the 4,872 training sentences contributes one decision per start to each policy. All reports below preserve their pairing.

**Agreement is not accuracy.** An aligned decision that follows a wrong lexical prediction increases agreement while decreasing accuracy.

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

Against ordinary training the aligned policy gained 144 net correct decisions where the ratio proxy was right. The overall net was only 101. That difference illustrates why greater agreement with a plausible teacher and more correct answers cannot be equated.

## 46. Intervening on the ranking, not the marginal target distribution

**27 Dec · 16:25–16:26 UTC · One fold; two newly trained endpoints.** A stronger test than comparing cached decisions was to preserve the values available for supervision while changing which cases received which ranks. If a particular lexical ordering were essential, a different ordering should have altered how much the student learned. The fold and endpoint set were limited by design. The comparison was not a new all-fold replication of PR67.

**Evidence:** [PR69](https://github.com/maxxie114/sentiment-transformer-experiment/pull/69), [PR70](https://github.com/maxxie114/sentiment-transformer-experiment/pull/70) · `experiments/nested_plain_rank_v1/prefit/` · `results/README.md`

- **Original ratio order:** each example kept its own probability from the archived ratio-weighted inner classifier that omitted its overlapping component.
- **Plain order:** five new logistic classifiers used the same inner fit rows, vocabulary, binary unigrams and bigrams, normalization, penalty and intercept, but with unit feature scales. Within each stratum the highest plain score received the highest original ratio probability, and so on. The sorted set of probability values stayed identical. This is not a student trained on raw plain-model probabilities.
- **Rotation and ordinary:** the former matches the original probability distribution but rotates the assignments; the latter uses only smoothed training labels.

The study held the 56,718-row training roster, outer exclusion, 18,591 linked inner components, fold-specific shuffles, dropout, masks, labels, optimizer and random starts fixed. The 1,070 strata matched on inner fold, training label, root/phrase role and exact length. Donors and recipients shared the same inner omission. Each was therefore excluded from the classifier supplying the other's score. No outer query answer informed any assignment. These exact rules do not guarantee separation by movie, review, or shorter shared phrases.

**The reassignment was substantial.** Both solvers gave identical probability assignments for all 56,718 slots, including 112 immovable singletons. A second sort verified the exact multiset in every group. The assignment changed 52,951 slots (93.36%) by more than 10⁻⁵, above the 14,180 required. Before mixing with gold labels, the mean absolute change was 0.070101 versus a floor of 0.024043: 29.16% of the original rotation's displacement, above the locked minimum of 10%. These checks admitted the neural comparison; they did not test accuracy.

### Accuracy and loss

| Training | 601 correct / 1,244 | 607 correct / 1,244 | Total / 2,488 | Accuracy | Log loss |
|---|---:|---:|---:|---:|---:|
| Plain order, new | 1,004 | 1,019 | 2,023 | 81.310% | 0.41276 |
| Ratio order | 1,005 | 1,019 | 2,024 | 81.350% | 0.41426 |
| Rotated | 993 | 1,001 | 1,994 | 80.145% | 0.45741 |
| Ordinary | 997 | 1,016 | 2,013 | 80.908% | 0.51634 |

| Plain order minus | Repairs / regressions | Δ accuracy | Descriptive paired 95% interval (pp) | Δ log loss |
|---|---:|---:|---:|---:|
| **Ratio order (primary)** | 54 / 55 | -0.040 pp | [-0.884, +0.804] | -0.00150 |
| Rotated | 103 / 74 | +1.166 pp | [+0.121, +2.251] | -0.04464 |
| Ordinary | 93 / 83 | +0.402 pp | [-0.683, +1.487] | -0.10358 |

The near tie is **not** the same as learning the same classifier. Relative to the original ratio order, start 601 repaired 27 and lost 28; start 607 repaired 27 and lost 27. One hundred distinct sentences changed on at least one start. Three improved on both starts, four worsened on both and two changed in opposite directions. The 109 changed decisions therefore came from 91 single-start and nine two-start changes. The positive secondary result against rotation does not overturn the primary comparison. This screen cannot tell whether ratio-derived probability *values* can be removed, because they were retained in both treatments.

## 47. Do gains concentrate on familiar adjacent tokens?

**27 Dec · 16:30–16:31 UTC · Post hoc stratification of the same replication.** An alternative explanation was that the lexical signal mostly fixed sentences that the fit already covered well. The audit used training-side pair familiarity and then examined the held decisions. The relevant heterogeneity comparison is the difference between subgroup gains, not whether one subgroup interval excludes zero and another does not.

**Evidence:** [PR71](https://github.com/maxxie114/sentiment-transformer-experiment/pull/71) · [experiments/training_pair_novelty_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md) · `membership.json` · `outcomes.json` · `summary.json`

**The observed gain extended to the less familiar half of the training folds.** On the half with more unfamiliar adjacent WordPiece pairs, aligned lexical supervision produced 71 more correct decisions than ordinary training: **+1.457 percentage points** (descriptive paired 95% interval +0.595 to +2.319). The gain on the more familiar half was +0.616 points. The **difference in gains** was +0.842 points, with an interval from −0.267 to +1.950. The first finding does not establish that unfamiliar combinations benefit *more*.

For each query sentence we counted how many adjacent pairs of content WordPieces never occurred together in that order in **its own outer fold's fit roster**, divided by the number of adjacent positions. The measure describes the text a student could see in training, not its learned attention or the rarity of a phrase in everyday language. A WordPiece can be punctuation or part of a word. Repeated positions count repeatedly. Special tokens and padding do not count. A pair never crosses a row boundary.

Within each fold we split the sentences in half by that fraction. No label, output, predicted confidence or error was used in the split. Each policy made two decisions for each sentence, using the two fixed starts. The average missing-pair fraction below weights each sentence equally, not each pair. A sentence with no pair would rank at zero; none occurred.

| Sample | Group | Sentences | Mean unseen-pair share | Mean pieces | Sentences with an unseen piece |
|---|---|---:|---:|---:|---:|
| Full | Less familiar | 2,436 | 44.50% | 24.29 | 1,150 |
| Full | More familiar | 2,436 | 18.89% | 21.78 | 348 |
| Balanced | Less familiar | 1,217 | 42.80% | 20.53 | 0 |
| Balanced | More familiar | 1,217 | 18.08% | 20.53 | 0 |

The full groups differ in length and individual-token coverage. To check whether the pattern survived without those two differences, we kept sentences containing only pieces previously seen in that fold's training data. We retained equal numbers in the original two groups at each exact length within each fold, using a second deterministic, outcome-blind ordering. There were 1,286 eligible less familiar and 2,088 eligible more familiar sentences. The check retained 1,217 on each side; it did not move a sentence between groups.

**On that smaller subset**, the aligned gain over ordinary training was +0.740 points for less familiar combinations and +0.247 for more familiar ones. The difference narrowed to +0.493 points. The less familiar half had a net loss in one of the four balanced folds (fold 2). These are descriptive checks, not independent replications. The changed subset cannot identify how much of the original difference was caused by length or unseen vocabulary.

Every comparison is aligned minus the listed control. A repair changes an incorrect decision to correct; a regression does the reverse. A difference row subtracts the gain for the more familiar group from that for the less familiar group. For example, the primary difference is `(71 − 30) / 4,872`, not 41 divided by all 9,744 decisions. The original PR67 net gains are recovered exactly: `71 + 30 = 101` over ordinary and `105 + 34 = 139` over rotation.

| Sample | Control | Group | Repairs / regressions | Net | Δ accuracy (pp) | Paired 95% interval (pp) | Δ log loss |
|---|---|---|---:|---:|---:|---:|---:|
| Full | Ordinary | Less familiar | 232 / 161 | +71 | +1.457 | [+0.595, +2.319] | -0.12569 |
| Full | Ordinary | More familiar | 152 / 122 | +30 | +0.616 | [-0.082, +1.314] | -0.06809 |
| Full | Ordinary | Difference | — | +41 | +0.842 | [-0.267, +1.950] | -0.05760 |
| Full | Rotation | Less familiar | 266 / 161 | +105 | +2.155 | [+1.252, +3.058] | -0.05660 |
| Full | Rotation | More familiar | 160 / 126 | +34 | +0.698 | [-0.041, +1.437] | -0.02811 |
| Full | Rotation | Difference | — | +71 | +1.457 | [+0.287, +2.627] | -0.02850 |
| Balanced | Ordinary | Less familiar | 106 / 88 | +18 | +0.740 | — | -0.11144 |
| Balanced | Ordinary | More familiar | 78 / 72 | +6 | +0.247 | — | -0.07282 |
| Balanced | Ordinary | Difference | — | +12 | +0.493 | — | -0.03862 |
| Balanced | Rotation | Less familiar | 138 / 83 | +55 | +2.260 | — | -0.06520 |
| Balanced | Rotation | More familiar | 83 / 67 | +16 | +0.657 | — | -0.02869 |
| Balanced | Rotation | Difference | — | +39 | +1.602 | — | -0.03651 |

The secondary difference against rotation was larger and its descriptive interval did not include zero. It is not interchangeable with the primary comparison. From the counts, rotation itself lost 34 decisions versus ordinary in the less familiar half and four in the more familiar half. The larger contrast therefore reflects both the aligned result and how the rotated control behaved. No uncertainty intervals were planned for the length-balanced subset.

Root resampling kept starts and treatments together within each fold and comparison half. Neither the classification of a pair as unseen nor balancing selected covariates made the comparison causal.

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

<a id="part-x-the-last-run-and-cancellation"></a>

# Part X. The last run and cancellation

## 54. Why an apparently finished program was still blocked

**27 Dec · 17:04–17:38 UTC.** Two statements about PR77 can appear to conflict. Its development package says real execution was blocked. The release contains 30 real terminal weight files. Both are correct for their respective dates. The package contained a negative admission snapshot and synthetic evidence, not time-traveling evidence of a later production run. The actual run required a new admission measurement and separate run, teacher and terminal records.

The initial full requirement was deliberately conservative:

| Allowance | Bytes | Why it was separate |
|---|---:|---|
| Free-space floor | 1,000,000,000 | Not available for planned checkpoints |
| Incidentals | 32,000,000 | Metadata, clocks, evidence and related files |
| One bounded transfer | 13,500,000 | One returned state, not 30 more local files |
| Thirty terminal states | 405,000,000 | 30 × 13,500,000 upper bound |
| Teacher staging | 8,000,000 | Required up front in addition to the student allowance |
| **Before target generation** | **1,458,500,000** | Full initial admission |
| **Before student one** | **1,450,500,000** | After the separate staging allocation |

A partial panel would have been smaller, but it would not have answered the same question. Counting a completed filename alone as 13.5 MB of released obligation would also allow a partial or corrupt file to create fictional capacity. Credit was tied to a validated complete prefix of the original order. For `n` completed verified arms the outstanding threshold was `1,045,500,000 + (30 − n) × 13,500,000` bytes. It was a guard, not a promise to fill the remaining space.

An earlier, separately authorized removal of one duplicate teacher-cache download had reclaimed 396,726,272 allocated bytes after checks against surviving copies and 129 originals. That authorization was consumed. A later review found 13 other identical local archive pairs totaling 253,042,688 allocated bytes, insufficient on their own. The two larger proposed duplicate downloads required a different check: one full-root archive had a verified independent external copy and matching restored members; the other had a byte-identical workspace ZIP as well as retained checkpoints. No proposed reclamation was credited while approval was pending. The verified transport kit was handed off separately and its access withdrawn. No real fit was under way then.

At 17:38 approval was recorded specifically for those two local downloads. The operator rechecked regular-file identity, no intervening symlink, device, inode, size, modification time, single-link status, archive CRC, content digests, retained original member digests, stored backing records, and competing descriptors or mappings. The check covered 10 full-root and 13 depth-archive entries. The second included a recovery note preserved inside the retained ZIP. The owner reported independent verification of the external full-root copy; the research environment did not inspect the owner’s computer directly.

The recorded removal at **17:38:54 UTC** changed free space from **1,051,914,240 to 1,486,024,704 bytes**. The observed increase was **434,110,464 allocated bytes**. Logical sizes summed to 434,104,377 bytes. The difference is filesystem allocation, not missing content. The originals, workspace backups, stored artifacts, external archive and receipts survived. The subsequent fresh initial admission reported 1,486,184,448 bytes; snapshots on a live filesystem need not be identical. No reserve reduction or smaller treatment grid was used.

## 55. The real PR77 run

**27 Dec · 17:39–18:05 UTC · production fitting, no evaluation.** By this point the operative study was no longer an aspiration in an engineering preflight. It had a specific code identity, a real-data roster construction, an irrevocable phase order, and a defined stopping rule. The historical PR27 package was checked against its 73-file source commitment. Original CPU build, helper identities and both untrained starts agreed. The process used two CPU threads and one interop thread with a 4 GiB cgroup limit; reported anonymous plus kernel memory at the admission check was about 1.86 billion bytes, below the configured pre-load threshold. The phase meter was changed to a standard-library wrapper because a timing executable was missing. The first wrapper stopped before any production directory was created. The frozen experiment code did not change.

### 55.1 Commitments that distinguish this run from a synthetic demonstration

| Record | SHA-256 |
|---|---|
| Delivered PR77 adapter archive | `1a3e5e80a1b1bd3bb7c60bb8a3606d70b65e2cd60814054fb2685757ff873a35` |
| Execution protocol | `3d5e91994ad96f56d6d9d73a2a30179b10b68f5de0d366d804169b6d103fc08e` |
| Actual run lock | `03b02fe6832e6b46c9d1c0de701c04901100de64eeed5c4a4279f607b7b38feb` |
| Real aggregate roster commitment | `d203223f51d0640f7c616524649d609a22c74f149c2f77b79c914e5f3fc5b4c6` |
| Sealed teacher panel | `1a6d330482c92b1cd11c09891e6f56c8cf30c3d6b80d330bbd4489ecb9beb571` |
| Terminal inventory | `d64a0fb306701714dc4e9490faf2564619ab7cdc60864577aec7d121098925c8` |

These are content commitments. They do not expose training rows and do not prove an externally trusted clock. The run lock binds protocol, roster, runtime and initialization. It is not the later **joint freeze** required for scoring. A terminal inventory proves neither that all private backup bytes were returned nor that a single inference took place.

### 55.2 All 25 teachers were newly fitted

Every outer complement contained 52,968 fit inputs. Within each complement the five cross-fitting groups received 10,594, 10,594, 10,594, 10,593 and 10,593 probabilities. Corresponding training counts were 42,374 or 42,375. No full outer-fit classifier supplied a probability to an example used to train that classifier. The code checked fit and omission membership, reconstructed training-only feature counts, and verified the log-count scaling, optimizer convergence and numerical agreement of two solvers. The largest logged primary/alternate margin disagreement was approximately `1.8163 × 10⁻⁶`. Fifty arrays are two numerical outputs for each of 25 teacher fits, not fifty independent teachers.

The rotation control reassigned probabilities within the same inner fold, human training label, root versus non-root status and exact length. Donors and recipients shared the same inner exclusion. Merely permuting indices would not prove that any training targets changed. The production check therefore required at least 42,375 absolute changes above `10⁻⁵` **and** mean absolute change above 0.03 in every outer fit.

| Outer block | Receiving rows | Changed by more than 10⁻⁵ | Mean absolute probability change |
|---:|---:|---:|---:|
| 0 | 52,968 | 52,853 | 0.244845 |
| 1 | 52,968 | 52,844 | 0.245662 |
| 2 | 52,968 | 52,864 | 0.248530 |
| 3 | 52,968 | 52,858 | 0.245478 |
| 4 | 52,968 | 52,864 | 0.247453 |

All five manipulations were substantial by the specified rule. There were **264,840 receiving slots**, not 264,840 unique source texts: the same eligible input can be in multiple outer fits. The 25 teachers and all 50 saved numerical arrays were checked before any student training began. The earlier sparse predictions used in PR74 and PR75 did not stand in for this fresh nested teacher panel.

### 55.3 A matched grid, not a leaderboard

The standalone architecture had 1,062,786 parameters. A 30,522-entry, 32-coordinate token table fed a bias-free projection to 64 dimensions; the two encoder layers used four heads and dropout 0.12. The 64-position limit included boundary tokens. The model pooled first-token, masked mean and masked maximum features for its binary head. None of the PR77 students inherited pretrained neural weights or pretrained neural teacher targets. **The WordPiece segmentation was inherited.** This is a different information budget from both the v0.3.0 locally learned tokenizer and the v0.5.0 pretrained-teacher lineage.

For a binary positive indicator `y`, ordinary smoothing at 0.035 gives `g = 0.965y + 0.0175`. The aligned positive target was `0.65g + 0.35p`, with `p` supplied by the inner teacher that withheld the receiving group. The rotated condition used `0.65g + 0.35p′`, with the within-stratum reassignment. Ordinary training used smoothed gold alone. Training with a two-class distribution does not require either a lexical classifier or an ensemble at inference.

The two controls were necessary. Aligned minus rotated tests how useful the *assignment* of confidence is given its overall within-stratum distribution. Aligned minus ordinary tests whether the full recipe is better than the unmodified learner. A deliberately bad rotation can make the former positive even when ordinary training is better. That was not a hypothetical concern after the spelling and lexical-basis controls.

Every treatment started from the same pristine model as its two partners for the corresponding seed. The optimizer was AdamW, peak rate 0.002, decay 0.02 and norm clip 1. Training used four passes with 276 updates each. The paired history included the learning rate, masked shape, gold labels and random state before and after each step, with supervision fingerprints checked separately. Equal realized stochastic traces do not imply identical gradients; different gradients are the intervention. The midpoint at 552 was an evidence record only. The saved terminal at 1,104 was the model-and-optimizer state.

### 55.4 Time ledger, by block and start

The table transcribes the recorded charged seconds from `snapshot/pr77-operator-v1/fit-01.log` in the publisher’s source handoff. The columns below are reordered into a common treatment order for comparison. The actual run varied order by block and seed. These are resource observations, not validation metrics.

| Block | Start | Aligned (s) | Rotated (s) | Ordinary (s) | Updates per treatment |
|---:|---:|---:|---:|---:|---:|
| 0 | 601 | 41.1360 | 40.9787 | 41.7942 | 1,104 |
| 0 | 607 | 40.9981 | 42.4522 | 42.4681 | 1,104 |
| 1 | 601 | 42.7339 | 42.1563 | 40.9853 | 1,104 |
| 1 | 607 | 45.9323 | 46.4422 | 42.6803 | 1,104 |
| 2 | 601 | 44.4694 | 44.0002 | 46.3347 | 1,104 |
| 2 | 607 | 43.0711 | 41.0884 | 45.0752 | 1,104 |
| 3 | 601 | 42.3379 | 41.1946 | 40.9148 | 1,104 |
| 3 | 607 | 41.8495 | 45.0453 | 42.0749 | 1,104 |
| 4 | 601 | 49.1569 | 49.0303 | 49.8018 | 1,104 |
| 4 | 607 | 49.8428 | 46.5565 | 47.5250 | 1,104 |

| Phase | Observed end, UTC | Elapsed wall seconds | Peak process RSS, KiB | Recorded outcome |
|---|---|---:|---:|---|
| Lock | 17:39:52.089 | 31.751 | 574,772 | Exit 0 |
| Targets | 17:42:22.247 | 146.973 | 665,768 | Exit 0 |
| Full fit | 18:05:22.979 | 1,372.799 | 876,808 | Exit 0 |

The 30 students completed **33,120** optimizer updates and closed all **90** reservations. Charged arm time totaled 1,320.127 seconds, mean 44.004 seconds; the observed longest closed segment was 25.9339 seconds. Setup plus two two-pass training segments were charged per arm. Total process wall time included other work. It is wrong to add all three time measures and call the sum training duration. The fit process itself lasted approximately 22 minutes 53 seconds. The cumulative memory-kill counter did not increase during this run.

## 56. The scoring plan that never ran

The protocol required a complete ordered roster, 30 distinct terminal identities, matched triplet traces, validators for the optimizer and random-state records, and **a separate returned-copy receipt for every terminal**. Only then could the operator write the execution commitment and joint freeze. The design intended to score all 30 endpoints once using their omitted training roots, then calculate the numerical audit from the saved decisions and logits without another prediction pass.

It would have produced 6,047 roots × two starts = 12,094 decisions per policy, 36,282 decisions in total. A paired bootstrap would resample **5,213 whole represented components** with both starts and all three policies together. The number of sampled roots varies with component sizes. The denominator for a draw was twice that draw’s actual number of roots, not a constant 12,094. The specified generator was PCG64, seed 20270115, 20,000 draws, one-based empirical ranks 500 and 19,500. Sensitivities included omitting each group and excluding the unique largest group of 436 roots. This is the new full-roster group count; the earlier PR67 sensitivity study had 4,232 groups and a largest group of 368 among its queries.

The advancement rule required at least **121 net additional decisions against each control**, both starts positive, at least four of five blocks positive, and mean unsmoothed log loss no worse. The primary contrast was aligned minus rotated. Aligned minus ordinary was also required, and rotated minus ordinary was to be reported. This was an internal scientific gate, never a release gate. **No criterion has an observed pass or fail for the final students.** Software for computing the criterion and a synthetic proof of its arithmetic exist. They do not supply its real value.

### 56.1 State at cancellation

Every terminal file was 12,918,808 bytes, below the 13,500,000-byte ceiling. Together the 30 files occupied **387,564,240 logical bytes**. Each had a distinct saved private artifact identity. The original terminal inventory, training ledgers and teacher evidence were retained. A copy being stored and a copy being independently returned and authenticated were different milestones.

By **18:23:38 UTC**, the latest fully checked prefix was **16 of 30**, or 206,700,928 bytes returned. All sixteen confirmed temporary entry points had been revoked and independently denied access with HTTP 404. The production receipt process took about 52 seconds per invocation over this prefix because each invocation reconstructed and checked the panel, not because the model was still learning. The observed free space was 1,082,519,552 bytes versus 1,045,500,000 required at that boundary. No further training was necessary for the protocol; **verification, not a failed optimizer or a fresh storage refusal, was the incomplete stage**.

A subsequent return was initiated near the stop. The record does not advance the confirmed count past 16. At approximately **18:25 UTC** the owner cancelled all research due to credit consumption. The remaining temporary access was revoked, the worker check found no active project worker, and the routine check reported no upcoming work for the agent at shutdown. No joint freeze, real score, independent numerical panel audit, or checkpoint selection followed. That is a stopping record, not a failed statistical test. No attempt to finish the remaining returns was made for this retrospective.

## 57. A distinct archival authorization, not a new research phase

**27 Dec · approximately 18:31–18:35 UTC for export and handoff; release publication reported separately.** The owner then requested preservation of the experiment code and, where possible, existing weights. This specifically authorized an archival exception for the already trained, unevaluated checkpoints. It did not authorize fitting, a new evaluation, a performance claim, or an upgrade of the recommended model. The archive terminology matters because a GitHub release can be a distribution mechanism without being a model promotion.

The terminal schema had exactly these top-level fields: `binding`, `model`, `opt`, `rng`, `stats`, `step`, `trace`. The trace stored digest strings; the statistics were per-step numerical summaries. The schema did not contain the training examples or prediction arrays. That did **not** make the raw serialized training state a desirable release asset. Only the `model` dictionary was exported, using restricted loading and Safetensors serialization. The archive did not need optimizer moments, RNG bytes, traces, batch metrics or provider custody identifiers.

| Export property | Recorded value |
|---|---|
| Independent model files | 30; complete five-by-two-by-three grid |
| Tensors per model | 35 FP32 tensors, 1,062,786 parameters |
| Unserialized numerical bytes | 4,251,144 per model; 127,534,320 total |
| Combined deliverable | `sst-pr77-30-UNEVALUATED-weights.zip` — 127,879,559 bytes, 36 entries including checksum manifest |
| Combined ZIP SHA-256 | `6ee29d5d761e7e192ca47f6779cc70b18cd260330865e3fbc4754d1ec098b5cb` |
| Source and run handoff | `sst-pr77-source-and-execution-archive.zip` — 252,071 bytes, 109 entries including checksum manifest |
| Source ZIP SHA-256 | `591b130a0f69a5f3a05ebaec8fcee5115d6203b2a64eaa0a0da757b05e287fa7` |

The companion material includes the architecture definition, model config, tokenizer config, vocabulary, per-endpoint manifest and checksums. The vocab came from the uncased DistilBERT tokenizer, not the pretrained network’s learned embedding values. The state files are bare dictionaries for the custom `Student` definition, **not** generic Hugging Face AutoModel bundles. The original model-digest convention binds each tensor’s name through the dictionary, its dtype, shape and numerical bytes. Model identity, serialized training-state identity and transport ZIP identity are distinct hashes. Converting formats can leave the first unchanged while changing the other two.

The combined ZIP was delivered in two transport pieces of 64,000,000 and 63,879,559 bytes to preserve the free-space floor. They were not two studies or separate model releases. The parent reported reassembly, full archive CRC, 35 payload hashes, the source package’s 108 payload hashes, and independent parsing of every model tensor with equality to the original model digests. The three temporary transfer entries were revoked and verified to return HTTP 404 at 18:35:21 UTC. This is **file integrity**, not prediction agreement or evaluation.

The source archive includes `run-summary.json`, `source-map.json`, `checkpoint-bundles.csv`, `local-arm-inventory.csv`, `release-assets.json`, `final30-weights.json`, `export_weights.py`, `model_definition.py`, `compare_git.py`, and the `snapshot/` tree. The comparison against the delivered adapter matched its 19 archive members. The local handoff recorded 91 exact snapshot files and three normalized operator scripts; it did not purport to be an independent remote Git-tree verification. The historical bundle catalog has overlapping entries for studies, archives, intermediate states and controls. Its 163 records and 140 local groups **must not be added as counts of independently trained models**. Not all older private checkpoints were cleared or exported.

The publisher subsequently confirmed the [PR78 archival integration](https://github.com/maxxie114/sentiment-transformer-experiment/pull/78) and the [archive-2026-12-27 release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27) with the 30 Safetensors. The ZIP hashes here identify the delivered files. The publisher independently compared the GitHub asset SHA-256 digests with the delivered files and verified both archives unchanged before publication at 18:41:16 UTC on 27 December 2026. The release did not supersede v0.5.0 as the SST recommendation.

<a id="part-xi-conclusions-and-accountability"></a>

# Part XI. Conclusions and accountability

## 58. What the project established, and at which level

### A practical classifier and three distinct kinds of progress

**First, the small CPU project shipped usable artifacts.** The initial baseline was strong enough to prevent an easy narrative of neural superiority. The v0.3.0 model showed that a teacher-free, locally tokenized random-init Transformer could clear 80% as a secondary benchmark point estimate. The v0.5.0 student made useful gains with a richer information budget and remained an offline model at inference. Both are meaningful, but their training resources differ.

**Second, the search uncovered failure modes of the evaluation itself.** The most consequential result was not the largest raw percentage. The 10.31-point internal difference demonstrated that a seemingly minor change in which related training phrases were available could dominate model changes of a few tenths of a point. The polarity audit made the mechanism more specific: access to a long phrase could be actively misleading when its label conflicted with that of its enclosing sentence. The whole-component work then showed that exposure controls have a price in sample size and relevance. The source of that price was not wholly identified.

**Third, a smaller student benefited from freshly cross-fitted lexical supervision.** The four-fold replication improved against two controls, not just an artificially damaged one. It used a plain student at inference. The result survived multiple ways of summarizing the existing predictions, including removing large dependency groups. But those summaries cannot reassign the original training rows. The later grouped sparse study changed the training membership; the final Transformer study would have tested that change on the student itself. Training those students did not complete the test.

### Which results should not be combined

- The original teacher’s 92.26% is on the previously used SST test. Its 90.94% is on development. Neither is the student’s accuracy or a claim about freshly trained compact lexical models.
- The earlier 92.94% internal selection signal is not the later 90.90% phrase-retained diagnostic. They share a general caution but have different students, cohorts and interventions.
- The 82.76% v0.5.0 test result and the 84.40% exploratory development maximum are not paired evaluations. A higher number on the latter does not establish a deployment gain.
- The 82.656% compact-student result has 9,744 correlated decisions from four historical training folds. The final panel had a different 12,094-decision-per-policy plan, of which no real scoring result was recorded.
- Lexical model scores, probability averages, nearest-neighbor label agreement, teacher imitation, training fit and generated minimal pairs answer different questions. None is a substitute for independently measured binary sentence accuracy of the released student.

### Which negative results were informative?

Negative findings came in more than one form. GRPO-style refinement lost its advantage at the prespecified endpoint. Several interventions, including lexical priming and the first tree relationship, had small positive point changes that did not establish robust gains. The depth and disagreement-mining comparisons moved in the wrong direction. The representation and clause branches demonstrated that a training signal could be learned without improving the downstream result. The spelling, lexical-basis and family-weighting comparisons showed why an ordinary baseline is necessary even when a randomized control seems compelling. The plain-rank near tie bounded the claim of specificity; it was not an equivalence test. An infeasible matching problem, a failed enrollment gate and a cancelled unscored panel are different again: none supplies a zero-effect estimate.

## 59. Changes that were considered but never established

| Proposal or early interpretation | Disposition in the retained record |
|---|---|
| Use a larger parameter ceiling as the objective | Not the initial design. The CPU study prioritized measured fit and inference cost. |
| Treat the faster reward run’s favorite checkpoint as the fixed-budget winner | Rejected by the matched final comparison. A standard repeat of the same sampled formulation was not the chosen later program. |
| Center representation targets because the student might match only their mean | Train-only comparison did not meet that rationale; the proposed centered retraining was skipped. |
| Train another student from the alternate multilingual teacher mixture | Teacher complementarity existed but the fixed combination failed its gate. |
| Replace the candidate with the best dev seed or choose a blend after the fact | Not the nomination protocol. Seed 201 remained fixed and the weight path selected the unchanged incumbent. |
| Treat movie clips, overall review ratings, document-edit labels or model votes as fresh written-sentence gold | No such independent benchmark was accepted. The blinded annotation workflow remained a protocol and synthetic check. |
| Broad-source 1,206-slot flow; subsequently relaxed two-slot exchange | Both failed before fitting. The tested comparison was a fresh 1,205-slot design. |
| Short, 24-step L2-SP follow-up | Superseded before treatment training by the complete 126-update design. Historical 24-step trajectories elsewhere were real but were not that intervention. |
| Half auxiliary examples in fresh teacher replay | Replaced by 12 teacher-only views appended per batch to preserve the full labeled passes. |
| Attribute the improvement specifically to ratio reweighting | The proxies agreed too often to isolate this, and reordering did not establish superiority or equivalence. |
| Correct previously reported scores by subtracting a group or phrase effect | Unsupported. The student, cohort, sample size and comparison change across studies. |
| Infer final grouped performance from synthetic outputs, earlier students or stored weights | Not permissible. No real predictions were produced for the final comparison. |

## 60. CPU accounting, coordination cost and cancellation

The project ran on existing CPU resources. A stage’s **elapsed wall seconds**, process **CPU seconds**, and conservatively **charged reservation seconds** describe different quantities. CPU seconds can exceed elapsed time with multiple threads. An abandoned reservation can use its full allowance in a conservative study ledger even if the computation ended earlier. Neither figure is the dollar price of an assistant conversation. The CPUs doing the learning were not the expensive language model tokens doing the coordination.

The owner’s cost question followed a period of unusually intensive assistant activity. The historical usage display reported **$940.96 current-period usage**, with **$920.96 bonus-covered**, and model rows of **$874.925 Astra**, **$61.521 Terra** and **$3.885 Sol**. A later usage-ledger snapshot during the first retrospective reported approximately **$945.73** for the current period beginning 26 December UTC. Its three named research conversations were approximately **$879.70**, **$62.10** and **$3.90**, with about **$0.03** of other usage. The conversation view and the model rows are not the same breakdown; the snapshots are not simultaneous. These were credit-accounting amounts, **not a statement of the owner’s cash payment**, and not a new billing query made for this document.

An earlier delegate disclosure recorded two external search amounts of $0.028 and $0.007, totaling **$0.035**. That is a specific historical disclosure, not a claim that all external-service components over the entire project summed to that amount. It should not be added to the later period total as though known to be uncounted. No defensible calculation converts a recollection of roughly $850 of available bonus balance into an exact overnight spend without timestamped balances, accruals, coverage and the associated ledger. The later $945.73 figure is not an end-of-project invoice either.

The strongest supported attribution is by conversation. The Astra research conversation dominated the recorded total. It held more than 3,600 message records including tool traffic by the time of the first retrospective. That is not 3,600 human questions and not a token count. Repeated long-context coordination, code generation, audits, recovery and archive handling, monitoring and handoffs plausibly explain a substantial burden. The available accounting does not divide the cost among individual experiments or tell how much a particular check would have saved if omitted. There is no basis to invoice the final 22-minute fit for the entire conversation.

There was genuine value in paired controls, independent arithmetic checks, careful data boundaries and preserving failures. There was also duplication. Multiple near-equivalent status checks and delivery verifications accumulated. Small dev effects repeatedly led to additional branches after the limits of that split were already apparent. Some reviews concerned drafts that were subsequently superseded. Most visibly, a one-object-at-a-time recovery policy repeatedly reconstructed the full panel before issuing each receipt. That was protective but costly. A reliable machine budget was not a sufficient budget for an autonomous assistant. The process lacked an effective cumulative credit checkpoint tied to the value of the next decision. The owner’s cancellation, not attainment of the accuracy goal, ended research.

## 61. Final disposition

| Item | Status at the documentation cutoff |
|---|---|
| SST recommendation | v0.5.0 IMDb continuation, 82.76% on the previously used original test |
| Teacher-free supervised scratch milestone | v0.3.0, 80.29% on that secondary benchmark |
| Candidate for an independent comparison | Seed 201, 83.60% on reused dev only; no fresh human benchmark result |
| Best observed lexical-transport endpoint | Old 467, leading projection, 84.40% on reused dev; secondary, not promoted |
| Strongest clearly separated review benchmark in this history | 91.97% classical IMDb; a different task |
| Final grouped Transformer panel | All 30 trained, stored and archived; 16 confirmed independent recovery receipts at cancellation; **not jointly frozen for scoring and not evaluated** |
| Promoted independent ≥90% SST student | None |
| Research state | Cancelled. Subsequent export and this retrospective are documentation and preservation only. |

The most defensible ending is an unanswered comparison with its artifacts intact. The project demonstrated a way to ask a stronger question about exposure and lexical supervision. It did not receive permission to finish answering it. No claim in the rest of the archive changes that boundary.

<a id="evidence-register"></a>

# Evidence register

## 62. Reading the project record without reopening a benchmark

The evidence references in each chapter are intended to work as a crosswalk. The early source paths are relative to the repository root; an unqualified Python module in those chapters belongs to `src/cpu_sentiment/`. Some later paths are relative to the **named integration package**, because publication and directory naming were separate operations. The archive’s actual file tree, not an assumed path on the current main branch, controls. The following entry points distinguish a paper, a code revision and an executed comparison.

| Period | Primary record or repository reference | What it establishes |
|---|---|---|
| Benchmark | [Original results at the recorded baseline revision](https://github.com/maxxie114/sentiment-transformer-experiment/blob/3ed2cad/reports/RESULTS.md), [docs/DATA_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/DATA_CARD.md), [docs/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/MODEL_CARD.md) | Task membership, representative selection, known duplicates, three-model result |
| Reward refinement | [v0.2.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.2.0), [configs/rft-prespecified.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/rft-prespecified.json), [reports/rft/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md) | Same starting checkpoint, shared milestones and terminal comparison |
| Supervised expansion | [v0.3.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.3.0), [configs/scratch-plus.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/scratch-plus.json), [reports/scratch-plus/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md) | Scratch lineage, added labeled material and secondary benchmark |
| Distillation | [v0.4.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.4.0), [reports/kd/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md), [reports/kd/teacher-dev.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/teacher-dev.json) | Teacher versus student, matched CE, first logit study |
| Representation | [v0.5.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.5.0), [docs/repr/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/PROTOCOL.md), [reports/repr/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md) | Separate core and deployment decisions, conditional extra data |
| Multiple domains | [PR12](https://github.com/maxxie114/sentiment-transformer-experiment/pull/12), [configs/research-imdb-eval-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-imdb-eval-v1.json), [configs/research-yelp-eval-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-yelp-eval-v1.json) | Review and sentence denominators, selection prior to evaluation |
| Confidence, trees and disagreement | [PR13](https://github.com/maxxie114/sentiment-transformer-experiment/pull/13), [PR14](https://github.com/maxxie114/sentiment-transformer-experiment/pull/14), [PR15](https://github.com/maxxie114/sentiment-transformer-experiment/pull/15), [reports/hardteach/report.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/hardteach/report.json) | Seed-201 lineage and alternative interventions |
| Continuations | [PR16](https://github.com/maxxie114/sentiment-transformer-experiment/pull/16) through [PR21](https://github.com/maxxie114/sentiment-transformer-experiment/pull/21) | Auxiliary replay, dropout, root supervision and contrastive geometry; distinguish a handoff from a fit |
| Composition and source coverage | [PR22](https://github.com/maxxie114/sentiment-transformer-experiment/pull/22) through [PR27](https://github.com/maxxie114/sentiment-transformer-experiment/pull/27) | Triple, target, mixture, corrected cohort and average controls |
| Execution base | [Pinned PR27 tree](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7) | Source inherited by later phases. This is not a claim that PR27 contains later results. |
| Full root to grouped control | Individual PR and file references at the head of Sections 19–51 | Frozen comparisons, separate read-only analyses, corrected interpretations |
| Final engineering | [PR76](https://github.com/maxxie114/sentiment-transformer-experiment/pull/76), [PR77](https://github.com/maxxie114/sentiment-transformer-experiment/pull/77) | Structural compilation and synthetic execution, not real outcomes |
| Final handoff | [PR78](https://github.com/maxxie114/sentiment-transformer-experiment/pull/78), `run-summary.json`, `final30-weights.json`, `WEIGHTS.sha256`, [archival release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27) | 30 trained, exported models and a deliberately absent score |

### Chronology and traceability limits

The original milestone notes are particularly useful for facts that a cleaned source tree can obscure: the interrupted seed-29 CE attempt; the scheduler and worker distinction; the different treatment of a planned and abandoned arm; the failed matching amendment; the chronology of exposure audits; the production storage refusal followed by a later successful admission; and the incomplete receipt prefix at cancellation. The report uses their summarized facts, not private conversation links or personal recovery paths. Delivery messages give an upper bound on when a fact was known, not a Git author date. Apparent overlaps in the timeline often reflect one study’s training while another study’s code, results or correction was being integrated.

The authors’ contemporaneous materials were the source for the technical tables and edited method descriptions in Parts V–IX. The archive names below locate the actual underlying writeups independently of repository directory conventions. Hash prefixes are for identification only, **not** a substitute for a full manifest or a signature. They refer to retained project documents and packages, not private training artifacts. The retrospective is intentionally limited to retained evidence: it cannot supply missing original per-seed reports, an independently timestamped preregistration, complete historical billing by action, retention guarantees, or model results for unexecuted proposals.

| Chapter | Retained source or result package | SHA-256 prefix |
|---|---|---|
| 19 | `sst-full-root-pr27-source-results.zip` | `06e712be0c1b5328` |
| 20 | `sst-fresh-seed-prefit-v1.zip` | `d749bf33f32dbbeb` |
| 21 | `sst-transfer-gap-audit-v1.zip` | `7f08150fb5030f04` |
| 22 | `sst-nine-arm-results-v1.zip` | `0bdaaf91791ea453` |
| 23 | `sst-confidence-results-v1.zip` | `b0277f8d3f368e17` |
| 24 | `sst-depth-six-results-v1.zip` | `65ac0b3827fa2b4f` |
| 25 | `sst-type-context-results-v1.zip` | `a7b16843185861a0` |
| 26 | `sst-lexical-transfer-diagnostic-v1.zip` | `69c14f86e850ccd3` |
| 27 | `sst-lexical-prime-results-v1.zip` | `5cdf3fc458486f6e` |
| 28 | `sst-lexical-readout-v1.zip` | `fce2f9671f5d2630` |
| 29 | `sst-lexical-transport-results-v1.zip` | `12a59afdecde30fe` |
| 30 | `sst-error-overlap-43-clean-v1.zip` | `9c48ab1c00b4b4dd` |
| 31 | `sst-clause-interaction-screen-v1.zip` | `f41d756016f078fa` |
| 32 | `sst-clause-interaction-results-v1.zip` | `cc3894c9bb6a67ec` |
| 33 | `sst-clause-geometry-v1.zip` | `1f71a0e698e425d1` |
| 34 | `sst-clause-center-results-v1.zip` | `bf4043aa1f752748` |
| 35 | `sst-training-span-audit-v1.zip` | `7372a527156f9d9b` |
| 36 | `sst-training-span-transformer-results-v1.zip` | `5ef78a44574787fb` |
| 37 | `sst-training-span-polarity-v1.zip` | `68f615007abedeef` |
| 38 | `sst-training-spelling-screen-v1.zip` | `3f57938ef66baece` |
| 39 | `sst-family-weight-results-v1.zip` | `c0bc9cd6e908f8b5` |
| 40 | `sst-independent-evidence-planning-v1.zip` | `112aa432e0b4f742` |
| 41 | `sst-lexical-basis-results-v1.zip` | `19ae75d917c97984` |
| 42 | `sst-lexical-complement-results-v1.zip` | `d24ed12fb8edbc32` |
| 43 | `sst-nested-student-results-v1.zip` | `78f34c967722a7ef` |
| 44 | `sst-nested-replication-results-v1.zip` | `640301bd24615032` |
| 45 | `sst-nested-lexical-proxy-audit-v1.zip` | `f7273ea7a149ebc6` |
| 46 | `sst-plain-rank-results-v1.zip` | `fc04e5e2cc81096a` |
| 47 | `sst-training-pair-novelty-v1.zip` | `515191fcba4357e0` |
| 48 | `sst-training-component-feasibility-v1.zip` | `17c6d0817763a881` |
| 49 | `sst-training-component-sensitivity-v1.zip` | `4092ff69ce3678df` |
| 50 | `sst-grouped-lexical-results-v1.zip` | `f5e23b219e142011` |
| 51 | `sst-rootless-control-results-v1.zip` | `7588779494a4e01a` |
| 52 | `sst-grouped-student-preflight-v1.zip` | `2dc767095b884048` |
| 53 | `sst-grouped-student-adapter-v1.zip` | `1a3e5e80a1b1bd3b` |

### Terminology used in the records

- **Root** means a complete training sentence. A phrase may have a human label of its own that differs from the enclosing root’s label. **Omitted** means unused by the fit predicting that root, not never used elsewhere in the study.
- **Start** refers to a random initialization or a continuation stream as specified locally. **Paired** means the comparison preserves linked decisions. It does not turn overlapping fits into independent training runs.
- **pp** means percentage points, not percentage change. **Fixed/lost**, **repairs/regressions** and **left-only/right-only** are ordered by the named comparison. **CE** and **log loss** are lower-is-better. Matching the hard decisions does not imply equal likelihoods or calibration.
- **Freeze** refers to the binding required for the particular analysis. A completed fit, an archive hash, a backup receipt and a joint scoring freeze are different events. Only the first three occurred in the final study, and independent returned-copy receipts covered only the confirmed prefix.

**End of the main narrative.** The publisher-verified chronology, supplementary tables and source register follow. Research remains stopped; the appendices add no model evaluation.

<a id="verified-git-timeline"></a>

# Appendix A. Verified publication timeline and complete method crosswalk

The following 74 milestones follow the main branch’s **first-parent integration order**, verified from Git at the evidence cutoff. Times are PST, not the UTC activity times in the main narrative. A merge can contain work performed earlier or concurrently. A pre-fit milestone is not counted as another trained model; a resumed run is not a fresh independent run. Source links point to the final archived edition, which may include later corrections. The manifest separately records each document’s last modification.

| # | Integrated, PST | Milestone | Status | Commit |
|---:|---|---|---|---|
| 01 | 2026-12-26 00:54:31 | [The initial contract: a small CPU classifier](#milestone-01) | Protocol | [6a306b6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6a306b608eb71197ee9f5809641237b363b1db45) |
| 02 | 2026-12-26 01:16:24 | [First measured baseline, scratch model and pretrained comparison](#milestone-02) | Completed; baseline competitive | [34fac9f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/34fac9f875958756cf2ba27425edf8529f850a39) |
| 03 | 2026-12-26 01:21:51 | [Reward refinement and categorical GRPO-style objectives](#milestone-03) | Negative at matched endpoint | [3ed2cad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3ed2cadd4f4adf161238a4b96b83a8d0cf68bdc7) |
| 04 | 2026-12-26 11:28:27 | [More labeled phrases: the first clear scratch improvement](#milestone-04) | Improved; secondary benchmark | [a69418a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a69418a8fcb81e4a32477b241f2cd8e04977e576) |
| 05 | 2026-12-26 12:53:38 | [Logit distillation from a strong sentiment teacher](#milestone-05) | Dev gain; no test gain | [e03c313](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e03c313d48a6399d75e97e18b42798b2d028ea22) |
| 06 | 2026-12-26 14:20:35 | [Larger students, hidden-feature transfer and auxiliary continuation](#milestone-06) | Recommended checkpoint produced; attribution limited | [2cd38aa](https://github.com/maxxie114/sentiment-transformer-experiment/commit/2cd38aacb3177b68aa14ce6c3bc8e4e2584ed970) |
| 07 | 2026-12-26 14:48:32 | [Renaming the portfolio project](#milestone-07) | Repository change; no experiment | [e3c4d26](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e3c4d26f695edaf608ece7d00592f04f665a7ef0) |
| 08 | 2026-12-26 15:27:25 | [Parallel questions: SST continuation, IMDb review models and Yelp transfer](#milestone-08) | IMDb success; SST target unresolved | [902282f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/902282f9f1fa9fbfcf6eca25c97c7629fb1bd4c1) |
| 09 | 2026-12-26 15:33:09 | [Selecting high-confidence teacher examples](#milestone-09) | Exploratory positive signal | [76de68d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/76de68dad62fada3018a7b392773b9955956966c) |
| 10 | 2026-12-26 15:59:17 | [Replaced-token pretraining and sentiment-tree pairs](#milestone-10) | Pretext null; tree-pair effect small | [70796dd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70796ddab652b19654f06e84d6118f91a12c8cd3) |
| 11 | 2026-12-26 16:42:23 | [Local order, hard-example selection, interpolation and counterfactual pairs](#milestone-11) | Mixed exploratory results; no promotion | [8319200](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8319200a640e86ea1cffd9a2104bbc04c539e96b) |
| 12 | 2026-12-26 17:07:48 | [Dropout consistency and frozen-self anchoring](#milestone-12) | No R-Drop accuracy gain | [560b912](https://github.com/maxxie114/sentiment-transformer-experiment/commit/560b912c4540922d9a6acc53db7209689931c095) |
| 13 | 2026-12-26 17:14:37 | [Replacing the student anchor with the original teacher](#milestone-13) | Negative comparison | [d643b40](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d643b40a72d4178d0cf3c4af6f867e93987b899a) |
| 14 | 2026-12-26 17:24:30 | [Supervised contrastive geometry](#milestone-14) | Negative comparison | [a4bcb5a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4bcb5a6f2f6bb12ba5a2fe3dd4545e69bb672b5) |
| 15 | 2026-12-26 17:32:12 | [Instance contrastive learning: two views of one sentence](#milestone-15) | Seed-sensitive exploratory signal | [aa815c0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aa815c07f3b5053ba3278527ecf9080bb2fc43f4) |
| 16 | 2026-12-26 17:48:47 | [Replicating instance contrastive continuation](#milestone-16) | Small, uncertain gain | [95f2f57](https://github.com/maxxie114/sentiment-transformer-experiment/commit/95f2f57f8b29b8be302999b1422df8433d944ac0) |
| 17 | 2026-12-26 18:00:47 | [Testing instance loss on a different lineage](#milestone-17) | Negative cross-lineage result | [cc72e3e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/cc72e3eb486351b0b58f19096222b43c459eac0c) |
| 18 | 2026-12-26 18:37:36 | [True sibling composition versus swapped siblings](#milestone-18) | Small, uncertain effect | [258e6c5](https://github.com/maxxie114/sentiment-transformer-experiment/commit/258e6c557e92dc7ed765a2070482914de6c11ee3) |
| 19 | 2026-12-26 18:52:14 | [Human phrase labels versus teacher phrase targets](#milestone-19) | No clear winner | [fb4e396](https://github.com/maxxie114/sentiment-transformer-experiment/commit/fb4e39632403f4f483fc4188856e30cc11e71e50) |
| 20 | 2026-12-26 19:04:18 | [A fixed mixture of four training-target sources](#milestone-20) | Negative result | [e5f26b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e5f26b0c51f32d56197a3a3c146a69f2bd563463) |
| 21 | 2026-12-26 19:27:51 | [Broader phrase coverage, failed feasibility and a reduced design](#milestone-21) | Small gain with substantive caveats | [122ba7c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/122ba7ccb8c4cc6204110847d99f65b92029338f) |
| 22 | 2026-12-26 19:48:09 | [Symmetric screening of old and broad phrase sources](#milestone-22) | Negative follow-up; metadata corrected | [5f2e013](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5f2e01335e2dd8de38516bb241c63e19dee32cd4) |
| 23 | 2026-12-26 20:04:12 | [Two-checkpoint parameter averaging](#milestone-23) | Negative result | [8300039](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8300039993b851443c2954937e7c1fd6b98653f7) |
| 24 | 2026-12-26 22:25:59 | [Fresh initialization instead of repeated continuation](#milestone-24) | Pre-fit protocol | [4ce0c21](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4ce0c21e4723af19c5e2ccc3e56fd97d59646a8a) |
| 25 | 2026-12-26 22:57:19 | [Full-root continuation with starting-point regularization](#milestone-25) | Small positive paired effect; target unmet | [a4ba317](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4ba317b3d4a018e1f917f5d008e29396cc2f58a) |
| 26 | 2026-12-26 23:00:28 | [A frozen-study evaluator and independent arithmetic audit](#milestone-26) | Evaluation infrastructure | [c1be6c1](https://github.com/maxxie114/sentiment-transformer-experiment/commit/c1be6c1343146baf134de4e0384792067c057bcb) |
| 27 | 2026-12-26 23:42:40 | [Investigating the teacher–student transfer gap](#milestone-27) | Diagnostic; not an accuracy experiment | [b3e4a8f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/b3e4a8f8afa4064ef2e2aa16c3e14462c683e1f2) |
| 28 | 2026-12-27 00:01:55 | [Designing aligned versus rotated confidence targets](#milestone-28) | Source and tests only | [a2bea34](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a2bea345b17485e0a928ad15e02e09566f14d388) |
| 29 | 2026-12-27 00:59:40 | [Nine fresh students: replay, rescored edits and annealing](#milestone-29) | Negative editing result | [7169511](https://github.com/maxxie114/sentiment-transformer-experiment/commit/71695111b6dadce193b4892c6a15efe1fc6c58d2) |
| 30 | 2026-12-27 01:02:38 | [Binding confidence continuations to audited parents](#milestone-30) | Execution lock | [6d0a9dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6d0a9dccb8ca409b58f645b1b3c36b3c1e73c313) |
| 31 | 2026-12-27 01:15:21 | [Confidence assignment changes probabilities more than accuracy](#milestone-31) | Near-zero accuracy effect | [4564626](https://github.com/maxxie114/sentiment-transformer-experiment/commit/456462629b6a86a7aaff0e3dddc6752123fa8b72) |
| 32 | 2026-12-27 01:21:49 | [Doubling contextual depth](#milestone-32) | Pre-fit capacity test | [0f57a09](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0f57a097312345c3d955652bff3807764933c832) |
| 33 | 2026-12-27 01:59:42 | [Six-block recovery at update 2,990](#milestone-33) | Operational interruption | [3615885](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3615885d20b11f94f1a2c648ac60beeebc106ce6) |
| 34 | 2026-12-27 02:12:57 | [Completing the first six-block seed](#milestone-34) | Training complete; not yet panel result | [a24dae4](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a24dae4dd4ca7d5e9f056c6319a0c2a8bbebb86c) |
| 35 | 2026-12-27 03:21:38 | [Six blocks versus three: more cost, lower mean accuracy](#milestone-35) | Negative capacity result | [240defb](https://github.com/maxxie114/sentiment-transformer-experiment/commit/240defb23f1a42e6c63b02d515eb6a67e5f3962c) |
| 36 | 2026-12-27 03:30:09 | [Separating token identity from teacher context](#milestone-36) | Training-only diagnostic and protocol | [065b027](https://github.com/maxxie114/sentiment-transformer-experiment/commit/065b027dcb10b0cadfacdf9113975a41918dc514) |
| 37 | 2026-12-27 04:10:56 | [First two type-context runs completed](#milestone-37) | Execution milestone | [e917d65](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e917d650a317b190d88991aa099e69eb0d7a56bb) |
| 38 | 2026-12-27 04:36:06 | [Type-context correction fails to improve the mean](#milestone-38) | Negative representation intervention | [70c28e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70c28e8727b61f60e8b9071f49f994c409448374) |
| 39 | 2026-12-27 04:44:23 | [Vocabulary-only lexical priming before the task](#milestone-39) | Pre-fit optimization intervention | [43f0a33](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43f0a33c31bc41bfd00e7914ff309501dcdc0cf7) |
| 40 | 2026-12-27 04:48:00 | [Why the lexical objective looked poorly transferred](#milestone-40) | Training-only diagnostic | [873cac2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/873cac2389f19f4e83a097ca2351a7c9ea7d720d) |
| 41 | 2026-12-27 05:23:22 | [Lexical priming completes two seeds](#milestone-41) | Execution milestone | [4340bea](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4340bea844da76ac6aaeef1ccce17d8fd8ea3fd7) |
| 42 | 2026-12-27 05:50:45 | [Full teacher embeddings versus a PCA projection](#milestone-42) | Training-fold linear diagnostic | [966c24e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/966c24e18fced509ac59845993c1e94206a05859) |
| 43 | 2026-12-27 05:55:43 | [Priming and lexical transport: better geometry, limited accuracy](#milestone-43) | Small uncertain gains; exploratory high-water mark | [f17cf9c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/f17cf9c96460cec8341110a42dc0677a3466790c) |
| 44 | 2026-12-27 06:00:05 | [A synthetic connective interaction the teacher understood](#milestone-44) | Behavioral screen passed | [9e5fd0a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9e5fd0aac217af8f5cf8f82fc4e8de763c10398c) |
| 45 | 2026-12-27 06:04:29 | [Transferring connective interaction with an ablated control](#milestone-45) | Pre-fit behavioral intervention | [8ef9099](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8ef9099205ff7ac2f1f0a9fa9a8329da92342caf) |
| 46 | 2026-12-27 06:14:12 | [The behavior transfers, but real-sentence accuracy declines](#milestone-46) | Behavioral success; classification failure | [bc0d277](https://github.com/maxxie114/sentiment-transformer-experiment/commit/bc0d2778ceac9d2da95cc24db807dfde81bcb704) |
| 47 | 2026-12-27 06:18:59 | [Cached error overlap and parameter displacement](#milestone-47) | Diagnostic; no new inference | [630f804](https://github.com/maxxie114/sentiment-transformer-experiment/commit/630f8046e3b2a5e5f6d60650f0f725d541ff61a7) |
| 48 | 2026-12-27 06:22:29 | [Centering the learned contrast back on the parent](#milestone-48) | Negative primary result | [a8cc38b](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a8cc38b9dc476a813af8cc3867a595cbed4d8701) |
| 49 | 2026-12-27 06:25:26 | [Phrase containment exposes a weakness in internal evaluation](#milestone-49) | Training-only exposure audit | [e57577a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) |
| 50 | 2026-12-27 06:29:35 | [A matched Transformer phrase-exposure experiment](#milestone-50) | Pre-fit structural test | [6791e35](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) |
| 51 | 2026-12-27 06:49:47 | [The apparent 90% result is a phrase-exposure effect](#milestone-51) | Diagnostic success; not target achievement | [d4576bd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0) |
| 52 | 2026-12-27 06:55:30 | [When the exposed phrase disagrees with the whole sentence](#milestone-52) | Mechanistic diagnostic | [aee1c99](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aee1c99b8c574183f86799b1c51709fd3d0d8004) |
| 53 | 2026-12-27 06:58:34 | [Character spelling features fail the ordinary-baseline gate](#milestone-53) | Screen rejected | [ec06aad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ec06aad035136d7a5a2d442ff494e7cb46848fd5) |
| 54 | 2026-12-27 07:01:53 | [Equalizing phrase-family influence](#milestone-54) | Pre-fit weighting rule | [3e6021c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3e6021c66f8cfbc42974dc6b6cce2710fae225c0) |
| 55 | 2026-12-27 07:05:19 | [Family weighting lowers loss but fails accuracy criteria](#milestone-55) | Negative pilot | [0c0cac3](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0c0cac3bf3081a675e21d0b73704a3edc2c4d5d5) |
| 56 | 2026-12-27 07:10:41 | [What would count as independent 90% evidence?](#milestone-56) | Planning calculation; no data collection | [948890e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/948890e74a5945fbd65f2ff2b228c582a4eb2dcf) |
| 57 | 2026-12-27 07:13:59 | [Sharing lexical structure inside a compact Transformer](#milestone-57) | Pre-fit parameterization | [7d0295e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/7d0295e2a009c23de7d463c5e0ed59e3378f09cc) |
| 58 | 2026-12-27 07:19:05 | [Lexical sharing beats rotation, but not by enough over ordinary training](#milestone-58) | Screen rejected | [713472d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/713472d52c57a1c3686ae58a248b91224236dfe0) |
| 59 | 2026-12-27 07:29:25 | [A lexical teacher contains useful signal beyond the compact student](#milestone-59) | Positive diagnostic gate | [4a9514a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) |
| 60 | 2026-12-27 07:33:01 | [Nested lexical cross-fitting for a standalone student](#milestone-60) | Pre-fit transfer protocol | [59f6bdc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9) |
| 61 | 2026-12-27 07:38:06 | [Nested lexical supervision passes the pilot](#milestone-61) | Positive internal result | [5ab90ad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5ab90ad67a707bc23f84482186c55eadfc0fcf1d) |
| 62 | 2026-12-27 07:45:31 | [Replicating across the other four folds](#milestone-62) | Pre-fit replication | [5434751](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5434751dbc3ecc568a87c6356d404b96e2be99ce) |
| 63 | 2026-12-27 08:14:41 | [Nested lexical supervision replicates across four folds](#milestone-63) | Positive internal replication | [4b12a90](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b) |
| 64 | 2026-12-27 08:22:16 | [Does the gain mean imitation of one specific lexical rule?](#milestone-64) | Cached diagnostic; mechanism qualified | [e224022](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e224022160b532f5096a3fb0729e37a88970c3c1) |
| 65 | 2026-12-27 08:25:13 | [Keeping target values but changing their ranking](#milestone-65) | Pre-fit ordering comparison | [9ffb2b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9ffb2b02482f065bd0ddc7ea7ab831b224ac1c28) |
| 66 | 2026-12-27 08:29:54 | [Plain ranking and ratio ranking essentially tie in observed accuracy](#milestone-66) | Negative improvement test | [1d0c866](https://github.com/maxxie114/sentiment-transformer-experiment/commit/1d0c8662970edacfc3aeef4395048242365610f2) |
| 67 | 2026-12-27 08:34:50 | [Where does nested supervision help: familiar versus novel word pairs?](#milestone-67) | Cached subgroup analysis | [84b8eda](https://github.com/maxxie114/sentiment-transformer-experiment/commit/84b8eda6ce17768d90fd02d17484e06b24d47b1e) |
| 68 | 2026-12-27 08:37:59 | [Connected components reveal residual structural dependence](#milestone-68) | Structural audit and new split design | [43605a7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43605a74026e17f1dd0199575c90d375c7b3b2f1) |
| 69 | 2026-12-27 08:43:24 | [Checking whether one component explains the replicated gain](#milestone-69) | Positive sensitivity result; not new validation | [dfd65e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dfd65e85cb07407d85b1c2458b41cd815cc87a89) |
| 70 | 2026-12-27 08:50:58 | [Whole-component grouping lowers lexical performance](#milestone-70) | Diagnostic loss under stricter rosters | [dffd0dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dffd0dc11a2e12a8bcf54f9d309cc90727742b3c) |
| 71 | 2026-12-27 08:56:49 | [Restoring rootless components recovers only part of the loss](#milestone-71) | Limited diagnostic recovery | [e50d8b2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e50d8b2da2fedc06e0b884f7a09d1f983f714786) |
| 72 | 2026-12-27 09:01:34 | [Full grouped-student preflight: structurally ready, storage blocked](#milestone-72) | Engineering preflight; no real fit | [30daefc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/30daefcdcd11c7f633acd50d1b2cfbdfe4324640) |
| 73 | 2026-12-27 09:08:45 | [A complete grouped execution adapter](#milestone-73) | Synthetic engineering success | [3a5c1d7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3a5c1d7ad18034b3b931ebfbf2c5a95983bddea6) |
| 74 | 2026-12-27 10:40:21 | [Production training completes; cancellation, export and archival delivery](#milestone-74) | Completed and archived; accuracy unknown | [ebf62d6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ebf62d67ba1bbbdd0b63fb111078308b07d82064) |

<a id="milestone-01"></a>

## A.01. The initial contract: a small CPU classifier

**Integrated:** 2026-12-26T00:54:31-08:00 (PST). **Status:** Protocol. [Commit 6a306b6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6a306b608eb71197ee9f5809641237b363b1db45).

The original goal was a public portfolio experiment with real training, reproducible evaluation and a usable sentiment interface. The proposed 100 M scale was a ceiling; hardware benchmarking would decide the actual size. Three candidates were required: a strong lexical baseline, a randomly initialized Transformer and a pretrained small BERT. This distinction matters because the later ambition of 90–100% accuracy did not erase the requirement to identify imported knowledge. The protocol also required reporting failures, seeds, latency and uncertainty, not just selecting a best-looking number.

**Primary records in this milestone:**

- [docs/experiment-protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/experiment-protocol.md)

<a id="milestone-02"></a>

## A.02. First measured baseline, scratch model and pretrained comparison

**Integrated:** 2026-12-26T01:16:24-08:00 (PST). **Status:** Completed; baseline competitive. [Commit 34fac9f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/34fac9f875958756cf2ba27425edf8529f850a39).

The first result established the reference point for the entire project. TF-IDF plus logistic regression reached 81.33% test accuracy, fine-tuned BERT 81.27%, and the scratch Transformer 78.64%. The lexical model got one more test example right than BERT. Development selection nevertheless favored BERT at 81.65%, so selecting it before the test was coherent with the recorded rule. The scratch model used 1,295,874 parameters and peaked at 77.41% dev. This was not a fair estimate of pretraining alone: architecture, tokenizer, size and upstream data all differed. The 479.9 seconds of timed fitting/benchmark steps are execution measurements, not a Hyperagent bill. The included error probes show why a binary classifier with a high softmax score is not a reliable conversational assistant.

**Primary records in this milestone:**

- [docs/DATA_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/DATA_CARD.md)
- [docs/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/MODEL_CARD.md)
- [reports/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md)
- [reports/commands.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/commands.md)
- [reports/local-review.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-review.md)
- [reports/protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/protocol.md)

<a id="milestone-03"></a>

## A.03. Reward refinement and categorical GRPO-style objectives

**Integrated:** 2026-12-26T01:21:51-08:00 (PST). **Status:** Negative at matched endpoint. [Commit 3ed2cad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3ed2cadd4f4adf161238a4b96b83a8d0cf68bdc7).

The first attempt to improve the trained scratch model changed the objective rather than the corpus. Continued CE, pure GRPO-style updates, a faster GRPO variant and GRPO plus CE all started from the same frozen weights. Three paired seeds and 346 final optimizer updates made the endpoint comparison meaningful. Continued CE averaged 77.56% dev; pure GRPO 76.95%; both faster GRPO and GRPO+CE 77.37%. A selected intermediate faster-GRPO checkpoint reached 77.87%, but that did not overturn the final-budget result. The reward was derived from already available labels. With 93.69% zero-variance reward groups in the faster arm, sampling often supplied little within-group learning signal. This was an actual reward-learning trial with a negative primary result, not an untried suggestion to “use RL.”

**Primary records in this milestone:**

- [docs/reward_design.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/reward_design.md)
- [reports/rft/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md)
- [reports/rft/local-review.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/local-review.md)

<a id="milestone-04"></a>

## A.04. More labeled phrases: the first clear scratch improvement

**Integrated:** 2026-12-26T11:28:27-08:00 (PST). **Status:** Improved; secondary benchmark. [Commit a69418a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a69418a8fcb81e4a32477b241f2cd8e04977e576).

The next intervention attacked data scarcity. The recipe expanded 6,920 roots to 67,079 deduplicated labeled phrases and roots and added consolidation on full sentences. The revised roots-only control reached 77.29% dev, whereas the expanded recipe averaged 81.61% over three seeds. The frozen median seed scored 80.29% on the previously used test. This is the clearest early practical improvement, but it combines supervision coverage and additional optimizer work; it does not isolate a better architecture. Training accuracy near saturation while dev lagged also argued against simply fitting the original small corpus longer. The record includes duplicate/conflict filtering and unknown-token counts because these changes altered what information the student could learn.

**Primary records in this milestone:**

- [docs/scratch-plus.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/scratch-plus.md)
- [reports/scratch-plus/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md)

<a id="milestone-05"></a>

## A.05. Logit distillation from a strong sentiment teacher

**Integrated:** 2026-12-26T12:53:38-08:00 (PST). **Status:** Dev gain; no test gain. [Commit e03c313](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e03c313d48a6399d75e97e18b42798b2d028ea22).

A 66,955,010-parameter DistilBERT sentiment teacher provided softened targets for randomly initialized 1.31 M students. The study varied teacher weight and temperature, then replicated the selected recipe and a matched CE control. Mean dev rose from 81.61% to 82.15%, but the frozen distilled student scored 79.96% on the secondary test, below CE at 80.29%. The paired difference was −0.33 pp with interval [−1.87,+1.21]. The teacher scored 90.94% dev and 92.26% test. Those figures established a transfer gap, not a promise that a small student could copy the teacher's ability from two output probabilities. The study consumed 23.82 minutes of charged wall compute under its own accounting, separate from agent-token spending.

**Primary records in this milestone:**

- [docs/kd/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/MODEL_CARD.md)
- [docs/kd/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/PROTOCOL.md)
- [docs/kd/RELEASE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/RELEASE.md)
- [reports/kd/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md)

<a id="milestone-06"></a>

## A.06. Larger students, hidden-feature transfer and auxiliary continuation

**Integrated:** 2026-12-26T14:20:35-08:00 (PST). **Status:** Recommended checkpoint produced; attribution limited. [Commit 2cd38aa](https://github.com/maxxie114/sentiment-transformer-experiment/commit/2cd38aacb3177b68aa14ce6c3bc8e4e2584ed970).

This stage enlarged the student and added projected hidden representations rather than relying only on class logits. Core CE, logit and feature arms were matched, and the report preserves the interrupted CE seed-29 execution instead of pretending it never happened. The feature seed-17 student scored 81.71% on the secondary test versus 80.56% CE and 79.85% logits. Its +1.15 pp comparison with CE had an interval crossing zero. A separately selected IMDb continuation reached 82.76% and became v0.5.0. Its comparator, selection rule, train-internal gate amendment and skipped optional refinement are important: the deployment choice and the primary feature-transfer attribution are different questions. High internal scores around 93% did not imply corresponding original-dev performance because the internal data had different exposure and selection properties.

**Primary records in this milestone:**

- [docs/repr/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/MODEL_CARD.md)
- [docs/repr/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/PROTOCOL.md)
- [reports/repr/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md)

<a id="milestone-07"></a>

## A.07. Renaming the portfolio project

**Integrated:** 2026-12-26T14:48:32-08:00 (PST). **Status:** Repository change; no experiment. [Commit e3c4d26](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e3c4d26f695edaf608ece7d00592f04f665a7ef0).

The repository was renamed from CPU Sentiment Lab to Sentiment Transformer Experiment. This was a presentation change, not a new model, dataset or training run. Historical module names and local paths can still contain cpu_sentiment or cpu-sentiment-lab. They refer to the same project lineage and should not be counted as separate experiments. No accuracy is associated with this milestone.

This milestone changed repository presentation without adding a standalone scientific result record.

<a id="milestone-08"></a>

## A.08. Parallel questions: SST continuation, IMDb review models and Yelp transfer

**Integrated:** 2026-12-26T15:27:25-08:00 (PST). **Status:** IMDb success; SST target unresolved. [Commit 902282f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/902282f9f1fa9fbfcf6eca25c97c7629fb1bd4c1).

This delivery contains several distinct experiments. Six SST continuation recipes tested replay, anchoring, ordinal labels, dropout and surface detokenization; the best observed original-dev continuation was 81.77%, only one sentence above its 81.65% starting checkpoint. On Yelp sentences that continuation scored 81.30% versus the incumbent's 82.60%. Separately, word/character lexical models, Naive-Bayes-style feature weighting, negation features, pseudo-labeling and sparse neural variants were developed on IMDb reviews. The frozen classical model scored 91.97% and the sparse neural model 91.76% on the official 25,000-review test. This was real >90% performance on a different problem, not the SST Transformer target. Initial tokenizer/serialization failures and memory pressure are recorded as operational failures, with sequential recovery rather than invented successful runs.

**Primary records in this milestone:**

- [docs/research/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/MODEL_CARD.md)
- [docs/research/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/PROTOCOL.md)
- [reports/research/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md)

<a id="milestone-09"></a>

## A.09. Selecting high-confidence teacher examples

**Integrated:** 2026-12-26T15:33:09-08:00 (PST). **Status:** Exploratory positive signal. [Commit 76de68d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/76de68dad62fada3018a7b392773b9955956966c).

Two same-sized cohorts of 13,197 cached training snippets were matched by teacher polarity and token-length bins. One used stable random selection; the other preferred larger absolute teacher margins. High-margin selection reached 82.22% original SST dev versus 81.08% for the random control, a ten-sentence gain. Because this was reused dev and a screened starting model, it was a lead for further investigation, not fresh validation. Teacher confidence was a heuristic; the comparison did not establish calibration or guarantee that the easiest teacher examples are always most useful. The later disagreement experiment would test a different selection intuition.

**Primary records in this milestone:**

- [reports/confidence/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/confidence/RESULTS.md)

<a id="milestone-10"></a>

## A.10. Replaced-token pretraining and sentiment-tree pairs

**Integrated:** 2026-12-26T15:59:17-08:00 (PST). **Status:** Pretext null; tree-pair effect small. [Commit 70796dd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70796ddab652b19654f06e84d6118f91a12c8cd3).

A fresh matched pair tested replaced-token detection on 36,000 unlabeled movie snippets before downstream sentiment training. The pretext task improved its own balanced accuracy, but both resulting students scored 692/872, or 79.36%, on original dev. Thus learning a pretext objective did not automatically improve sentiment. The extra pretext data and compute were not matched to a supervised alternative. A separate parent/child comparison used real tree relationships versus shuffled same-label children: 81.54% versus 81.19%. Its small difference and overlapping error slices did not establish a general compositional solution. The chapter keeps these experiments separate from the earlier confidence-selection result repeated for context.

**Primary records in this milestone:**

- [docs/research/SST_PRETEXT_NEXT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PRETEXT_NEXT.md)
- [docs/research/SST_TREE_PAIR.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TREE_PAIR.md)
- [reports/pretext/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/pretext/RESULTS.md)

<a id="milestone-11"></a>

## A.11. Local order, hard-example selection, interpolation and counterfactual pairs

**Integrated:** 2026-12-26T16:42:23-08:00 (PST). **Status:** Mixed exploratory results; no promotion. [Commit 8319200](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8319200a640e86ea1cffd9a2104bbc04c539e96b).

This milestone combines four interventions. A signed local-neighbor adapter was intended to expose word-order information, but averaged 82.61% dev versus replay 82.84% and a symmetric adapter 83.14%. The signed mechanism did not beat either control. Teacher/student disagreement sampling was worse than stratified random selection: the random arms reached 83.60% and 83.94%, while disagreement reached 81.08% and 82.11%. A fixed weight interpolation between compatible descendants offered no new winning endpoint. Authentic counterfactual sentence pairs were compared with shuffled pairs, with small and inconsistent differences. Synthetic order probes remained weak and were not human-labeled evaluation. This stage produced the seed 201 lineage used repeatedly later, but its nomination must not be confused with a new independent benchmark.

**Primary records in this milestone:**

- [docs/research/SST_COUNTERFACTUAL_TRAIN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COUNTERFACTUAL_TRAIN.md)
- [docs/research/SST_DISAGREEMENT_SAMPLING.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_DISAGREEMENT_SAMPLING.md)
- [docs/research/SST_LOCAL_ORDER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER.md)
- [docs/research/SST_LOCAL_ORDER_PROVENANCE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER_PROVENANCE.md)
- [docs/research/SST_WEIGHT_PATH.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_WEIGHT_PATH.md)
- [reports/local-order/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md)

<a id="milestone-12"></a>

## A.12. Dropout consistency and frozen-self anchoring

**Integrated:** 2026-12-26T17:07:48-08:00 (PST). **Status:** No R-Drop accuracy gain. [Commit 560b912](https://github.com/maxxie114/sentiment-transformer-experiment/commit/560b912c4540922d9a6acc53db7209689931c095).

R-Drop adds agreement pressure between two dropout views. Its control already performed the two encoder passes, allowing the comparison to focus on the added consistency objective. Both seeds tied their controls exactly in correct counts: 731/872 and 727/872. A separate gold-only comparison against the frozen-self anchor lost one sentence for seed 401 and tied for seed 409. These results showed no robust improvement from the additional consistency term. Equal accuracy counts do not imply identical individual predictions. The records also document recovery behavior and distinguish a continuation from a fresh random start.

**Primary records in this milestone:**

- [docs/research/RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/RECOVERY.md)
- [docs/research/SST_RDROP_CONTINUATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_CONTINUATION.md)
- [docs/research/SST_RDROP_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_RESULTS.md)

<a id="milestone-13"></a>

## A.13. Replacing the student anchor with the original teacher

**Integrated:** 2026-12-26T17:14:37-08:00 (PST). **Status:** Negative comparison. [Commit d643b40](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d643b40a72d4178d0cf3c4af6f867e93987b899a).

The next question was whether the stronger original teacher should replace frozen-student root targets during continuation. Both teacher-target arms scored 726/872, or 83.26%, versus the reused student-anchor controls at 731 and 727 correct. The contrast was negative for both seeds. A strong teacher can still be a poor replacement for an anchor that preserves useful task-specific behavior in a particular continuation recipe. This did not prove teacher supervision generally harmful; it tested a narrow substitution after a substantial inherited training history. The independent-source roster in this milestone was planning material, not evidence that a new external test had been collected and evaluated.

**Primary records in this milestone:**

- [docs/research/INDEPENDENT_SOURCE_ROSTER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/INDEPENDENT_SOURCE_ROSTER.md)
- [docs/research/SST_TEACHER_ROOT_ABLATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TEACHER_ROOT_ABLATION.md)
- [docs/research/TEACHER_ROOT_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/TEACHER_ROOT_RECOVERY.md)

<a id="milestone-14"></a>

## A.14. Supervised contrastive geometry

**Integrated:** 2026-12-26T17:24:30-08:00 (PST). **Status:** Negative comparison. [Commit a4bcb5a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4bcb5a6f2f6bb12ba5a2fe3dd4545e69bb672b5).

The student received an auxiliary objective pulling representations of the same sentiment class together. Both continuations used the existing gold-label and self-anchor losses and the same root schedule. Adding supervised contrastive loss at weight 0.1 and temperature 0.3 produced 729/872 and 724/872, below controls at 731 and 727. The extra similarity computation increased FLOPs even though update counts and encoder passes were matched. The result therefore offered no reason to attribute a practical benefit to this geometry under the tested recipe. It did not rule out all contrastive training, and it led to a different notion of positives in the next experiment.

**Primary records in this milestone:**

- [docs/research/SST_SUPCON_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RECOVERY.md)
- [docs/research/SST_SUPCON_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RESULTS.md)
- [docs/research/SST_SUPCON_ROOT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_ROOT.md)

<a id="milestone-15"></a>

## A.15. Instance contrastive learning: two views of one sentence

**Integrated:** 2026-12-26T17:32:12-08:00 (PST). **Status:** Seed-sensitive exploratory signal. [Commit aa815c0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aa815c07f3b5053ba3278527ecf9080bb2fc43f4).

Instead of treating all same-label sentences as positives, instance InfoNCE paired the two dropout views of each sentence. Other sentences became negatives, including potentially semantically similar examples. One continuation lost two correct decisions relative to its control, while the other gained six and reached 84.06% dev. That inconsistency motivated a replication rather than a promotion. The point of the mechanism was to preserve sentence identity under dropout; the classification result could not be inferred from the contrastive objective alone. These two continuations shared the seed 201 base and were not independent initializations.

**Primary records in this milestone:**

- [docs/research/SST_INSTANCE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RECOVERY.md)
- [docs/research/SST_INSTANCE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RESULTS.md)
- [docs/research/SST_INSTANCE_ROOT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_ROOT.md)

<a id="milestone-16"></a>

## A.16. Replicating instance contrastive continuation

**Integrated:** 2026-12-26T17:48:47-08:00 (PST). **Status:** Small, uncertain gain. [Commit 95f2f57](https://github.com/maxxie114/sentiment-transformer-experiment/commit/95f2f57f8b29b8be302999b1422df8433d944ac0).

Two new continuation seeds compared the real instance objective with a sham that retained the same computation. Seed 419 tied at 728/872; seed 421 improved from 729 to 731. The mean effect was +0.11 pp with interval [−0.46,+0.69]. This narrowed the earlier impression of a strong gain: a positive result in one seed did not reproduce as a substantial average advantage. The train-internal nominee did not replace the fixed independent-evaluation candidate or the published v0.5.0 recommendation. The safe-resume work is part of this milestone's engineering contribution, not additional accuracy evidence.

**Primary records in this milestone:**

- [docs/research/SST_INSTANCE_REPLICATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION.md)
- [docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md)
- [docs/research/SST_INSTANCE_REPLICATION_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RESULTS.md)

<a id="milestone-17"></a>

## A.17. Testing instance loss on a different lineage

**Integrated:** 2026-12-26T18:00:47-08:00 (PST). **Status:** Negative cross-lineage result. [Commit cc72e3e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/cc72e3eb486351b0b58f19096222b43c459eac0c).

The same contrastive idea was transferred to a different starting lineage to test whether the earlier signal depended on a favorable ancestor. One pair tied at 688/872, and the other scored 686 versus 689. The mean effect was −0.17 pp. The lower absolute scores are contextual rather than a matched comparison with seed 201: changing the parent changes the experiment. The important conclusion is that the added instance objective did not reliably help this lineage either. Sham and treatment computed the same contrastive graph, with the weight switched from zero to 0.1.

**Primary records in this milestone:**

- [docs/research/SST_INSTANCE_TRANSFER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER.md)
- [docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md)
- [docs/research/SST_INSTANCE_TRANSFER_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RESULTS.md)

<a id="milestone-18"></a>

## A.18. True sibling composition versus swapped siblings

**Integrated:** 2026-12-26T18:37:36-08:00 (PST). **Status:** Small, uncertain effect. [Commit 258e6c5](https://github.com/maxxie114/sentiment-transformer-experiment/commit/258e6c557e92dc7ed765a2070482914de6c11ee3).

This experiment used genuine parent/left/right-child relationships from SST trees, compared with grade-matched swapped siblings. Five-grade annotations supplied an auxiliary ordinal relationship, but the deployed task remained binary sentiment. True relationships gained two correct decisions for one continuation and tied for the other, for +0.11 pp on reused dev. The interval crossed zero. The same inputs, supervised losses and paired randomness made this more interpretable than simply adding tree data without a control, but the measurement did not establish a compositional breakthrough. Training-label structure was the intervention; neither the primary benchmark nor the student was replaced with a five-class teacher.

**Primary records in this milestone:**

- [docs/research/SST_COMPOSITION_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RECOVERY.md)
- [docs/research/SST_COMPOSITION_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RESULTS.md)
- [docs/research/SST_COMPOSITION_TRIPLES.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_TRIPLES.md)

<a id="milestone-19"></a>

## A.19. Human phrase labels versus teacher phrase targets

**Integrated:** 2026-12-26T18:52:14-08:00 (PST). **Status:** No clear winner. [Commit fb4e396](https://github.com/maxxie114/sentiment-transformer-experiment/commit/fb4e39632403f4f483fc4188856e30cc11e71e50).

The selected 1,206 training phrases contained 603 examples of each binary class. The comparison asked whether their human labels or teacher probabilities made better continuation targets. Gold targets gained two decisions for seed 461 and lost four for seed 467, averaging −0.11 pp against teacher targets. Neither target type was established as superior. Later audits clarified that conflict screening at this point applied to the selected endpoints, not all occurrences across the whole tree corpus. That distinction matters when interpreting later source-coverage experiments; the original measured score is retained rather than retroactively rewritten.

**Primary records in this milestone:**

- [docs/research/SST_PHRASE_TARGETS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS.md)
- [docs/research/SST_PHRASE_TARGETS_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RECOVERY.md)
- [docs/research/SST_PHRASE_TARGETS_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RESULTS.md)

<a id="milestone-20"></a>

## A.20. A fixed mixture of four training-target sources

**Integrated:** 2026-12-26T19:04:18-08:00 (PST). **Status:** Negative result. [Commit e5f26b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e5f26b0c51f32d56197a3a3c146a69f2bd563463).

Combining target sources was intended to provide more useful supervision than one teacher alone. This was a mixture of training targets, not an inference ensemble. Both mixture continuations lost accuracy relative to the existing teacher-target controls: 727 versus 730 correct, and 726 versus 731. The mean difference was −0.46 pp, with a conditional reused-dev interval below zero. This is a negative result for the frozen mixture under this recipe, not a general theorem that ensembles fail. The source notes preserve target construction and the exact controls so that the failed idea can be understood without selecting another mixture after seeing the outcome.

**Primary records in this milestone:**

- [docs/research/SST_ENSEMBLE_TARGETS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS.md)
- [docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md)
- [docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md)

<a id="milestone-21"></a>

## A.21. Broader phrase coverage, failed feasibility and a reduced design

**Integrated:** 2026-12-26T19:27:51-08:00 (PST). **Status:** Small gain with substantive caveats. [Commit 122ba7c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/122ba7ccb8c4cc6204110847d99f65b92029338f).

The initial 1,206-slot coverage construction did not meet its stated constraints. A separately declared reduced comparison used 1,205 matched slots and four new continuations, rather than passing off the incomplete design as successful. Broader phrases gained +0.17 pp on reused dev, an uncertain effect. Post-run audits found that disjoint designated witness roots did not imply disjoint tree content: 51 broad phrase keys occurred in 72 old-source trees. The old and broad cohorts also used different conflict-screening scopes. Canonical text matching was not raw-text equality, and the SciPy version was observed later rather than fully pinned before selection. These qualifications are part of the result, not footnotes that can be dropped when citing the gain.

**Primary records in this milestone:**

- [docs/research/SST_PHRASE_COVERAGE_AMENDMENT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_AMENDMENT.md)
- [docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md)
- [docs/research/SST_PHRASE_COVERAGE_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_DESIGN.md)
- [docs/research/SST_PHRASE_COVERAGE_ERRATA.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_ERRATA.md)
- [docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md)
- [docs/research/SST_PHRASE_COVERAGE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RECOVERY.md)
- [docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md)
- [docs/research/SST_PHRASE_COVERAGE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RESULTS.md)
- [reports/phrase-coverage/corrections/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/phrase-coverage/corrections/README.md)

<a id="milestone-22"></a>

## A.22. Symmetric screening of old and broad phrase sources

**Integrated:** 2026-12-26T19:48:09-08:00 (PST). **Status:** Negative follow-up; metadata corrected. [Commit 5f2e013](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5f2e01335e2dd8de38516bb241c63e19dee32cd4).

To address the preceding asymmetry, both cohorts underwent the same neutral/conflict and cross-tree screening. The final comparison retained 756 pairs, balanced at 378 per class, and ran four new 24-update continuations. The broader source averaged −0.17 pp against the old source. Its best endpoint reached 735/872, but the paired effect was not positive. Later corrections documented five metadata files missing from the direct input manifest, added tests after the run, and uncertainty about the timing of a parallel feasibility review. The scores did not change; the strength of the provenance claim did. A public package and a later content audit do not retroactively prove blind preregistration.

**Primary records in this milestone:**

- [docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md)
- [docs/research/SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md)
- [docs/research/SST_SYMMETRIC_SCREEN_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RECOVERY.md)
- [docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md)
- [docs/research/SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md)
- [reports/symmetric-screen/corrections/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/symmetric-screen/corrections/README.md)

<a id="milestone-23"></a>

## A.23. Two-checkpoint parameter averaging

**Integrated:** 2026-12-26T20:04:12-08:00 (PST). **Status:** Negative result. [Commit 8300039](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8300039993b851443c2954937e7c1fd6b98653f7).

Compatible update-16 and update-24 states were averaged to test whether a smoother point on each trajectory would classify better. Across four related trajectories, averaging lost a mean 0.14 pp relative to the final checkpoint. This was weight averaging, not probability ensembling and not a complete stochastic-weight-averaging training schedule. The update-16 states had an additional provenance qualification: they were verified against previously published intermediate archives, but were not independently bound by the predecessor's final freeze itself. Replay also required reconstructing the exact source inventory and a missing test fixture. The preserved result is no benefit under this specific two-point construction.

**Primary records in this milestone:**

- [docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md)
- [docs/research/SST_CHECKPOINT_AVERAGE_PROVENANCE_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_PROVENANCE_ERRATUM.md)
- [docs/research/SST_CHECKPOINT_AVERAGE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RECOVERY.md)
- [docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md)

<a id="milestone-24"></a>

## A.24. Fresh initialization instead of repeated continuation

**Integrated:** 2026-12-26T22:25:59-08:00 (PST). **Status:** Pre-fit protocol. [Commit 4ce0c21](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4ce0c21e4723af19c5e2ccc3e56fd97d59646a8a).

After many small changes to a single lineage, the program prepared a new nine-arm study: three fresh seeds, each with clean replay, teacher-rescored edits and edits with teacher-weight annealing. The intended advantage was a clearer test of training interventions without inheriting a repeatedly selected continuation endpoint. Edited inputs did not receive invented human labels. All arms would receive 5,082 updates and final-only scoring after a full freeze. This chapter records the design and resumable trainer only; the later nine-arm chapter contains the measured outcome. Its code publication time is not the completion time of all nine fits.

**Primary records in this milestone:**

- [experiments/fresh_seed_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/README.md)
- [experiments/fresh_seed_v1/study/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/study/DESIGN.md)

<a id="milestone-25"></a>

## A.25. Full-root continuation with starting-point regularization

**Integrated:** 2026-12-26T22:57:19-08:00 (PST). **Status:** Small positive paired effect; target unmet. [Commit a4ba317](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4ba317b3d4a018e1f917f5d008e29396cc2f58a).

Eight new 126-update continuations compared a pull toward seed 201 weights with matched zero-penalty controls. L2-SP improved all four pairs, raising the mean from 83.400% to 83.716%, a +0.315 pp effect. Only ten distinct dev sentences changed correctness in any pair, and the best endpoint was 731/872. Mean log loss slightly worsened. The measured gain is useful as a narrow regularization observation, but it neither closed the gap to 90% nor supplied independent evidence. Post-run plan inspection also corrected the impression of exactly class-balanced phrase batches: the actual plans were concatenated permutations, shared by both conditions. Runtime and parameter-distance diagnostics are preserved alongside that qualification.

**Primary records in this milestone:**

- [docs/research/SST_FULL_ROOT_L2SP_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_L2SP_DESIGN.md)
- [docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md)
- [docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md)
- [docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md)
- [docs/research/SST_L2SP_RUNTIME.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_L2SP_RUNTIME.md)

<a id="milestone-26"></a>

## A.26. A frozen-study evaluator and independent arithmetic audit

**Integrated:** 2026-12-26T23:00:28-08:00 (PST). **Status:** Evaluation infrastructure. [Commit c1be6c1](https://github.com/maxxie114/sentiment-transformer-experiment/commit/c1be6c1343146baf134de4e0384792067c057bcb).

The nine-arm study needed a separate evaluator that would verify the entire frozen panel before opening development predictions. This milestone added that machinery and an independent arithmetic path. It is important to distinguish engineering completeness from statistical independence: a second implementation can catch counting or binding errors, but it does not create a new dataset. No accuracy result belongs to this protocol milestone by itself. The later result reports which checkpoints were frozen, what was scored and what the independent calculation reproduced.

**Primary records in this milestone:**

- [experiments/fresh_seed_v1/EVALUATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/EVALUATION.md)

<a id="milestone-27"></a>

## A.27. Investigating the teacher–student transfer gap

**Integrated:** 2026-12-26T23:42:40-08:00 (PST). **Status:** Diagnostic; not an accuracy experiment. [Commit b3e4a8f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/b3e4a8f8afa4064ef2e2aa16c3e14462c683e1f2).

The audit asked why a teacher around 91% dev was not producing similarly strong students. One concrete finding was target compression: 61,862 of 66,215 primary examples had teacher margins outside the ±5 cap, and 61,728 both saturated and agreed with gold. Among 8,534 edited pairs, 8,086 had identical margins after clipping even though raw margins differed. That means many apparently different teacher class targets conveyed the same capped probability. The student also received only projected portions of the teacher's representations and a limited training schedule. These observations motivated a controlled confidence-assignment test; they did not establish that removing clipping or increasing teacher weight would solve the gap. Gradient clipping rates and context coverage were diagnostics, not new accuracy scores.

**Primary records in this milestone:**

- [experiments/transfer_gap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/transfer_gap_v1/README.md)

<a id="milestone-28"></a>

## A.28. Designing aligned versus rotated confidence targets

**Integrated:** 2026-12-27T00:01:55-08:00 (PST). **Status:** Source and tests only. [Commit a2bea34](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a2bea345b17485e0a928ad15e02e09566f14d388).

The new root-stage design kept teacher sign and confidence histograms matched while changing which sentence received which confidence. Capped targets, aligned transformed confidence and a within-stratum rotation would be compared with the existing gold-only continuation. The main question was whether sentence-specific confidence mattered, not whether making every target more certain helped. This handoff contained source and synthetic tests only. It explicitly required a later execution lock bound to real completed parents before fitting. Treating its existence as an executed experiment would inflate the experiment count.

**Primary records in this milestone:**

- [experiments/confidence_control_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/README.md)
- [experiments/confidence_control_v1/confidence-v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/confidence-v1/DESIGN.md)

<a id="milestone-29"></a>

## A.29. Nine fresh students: replay, rescored edits and annealing

**Integrated:** 2026-12-27T00:59:40-08:00 (PST). **Status:** Negative editing result. [Commit 7169511](https://github.com/maxxie114/sentiment-transformer-experiment/commit/71695111b6dadce193b4892c6a15efe1fc6c58d2).

All nine fresh runs completed 5,082 updates. Clean replay averaged 79.47% original dev, teacher-rescored edits 79.20%, and edits with annealing 79.63%. The primary edit-minus-replay effect was −0.268 pp; annealing versus edit was +0.420 pp but varied by seed and worsened mean log loss. The highest endpoint was 706/872, or 80.96%, below the older selected lineage. These results do not isolate the reason the old lineage was stronger, because its history differed. They do reject the idea that this narrow one-token edit intervention reliably improved the fresh recipe. The study recorded 45,738 updates and about 9,785 summed training-segment wall seconds, with separate cache and scoring costs.

**Primary records in this milestone:**

- [experiments/fresh_seed_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/results-v1/README.md)

<a id="milestone-30"></a>

## A.30. Binding confidence continuations to audited parents

**Integrated:** 2026-12-27T01:02:38-08:00 (PST). **Status:** Execution lock. [Commit 6d0a9dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6d0a9dccb8ca409b58f645b1b3c36b3c1e73c313).

This milestone connected the earlier confidence design to actual completed clean-replay parents and their saved step-4,830 states. The later branches would perform the same 252 root updates, while the original gold-only endpoints remained historical controls and were not refitted. The distinction between the source-review archive and execution lock prevents a common provenance error: code written before a parent result is not automatically a fully bound run protocol. This was an adaptive follow-up, and the parent results were known before execution. No new confidence accuracy result was available yet.

**Primary records in this milestone:**

- [experiments/confidence_control_v1/execution-lock-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/execution-lock-v1/README.md)

<a id="milestone-31"></a>

## A.31. Confidence assignment changes probabilities more than accuracy

**Integrated:** 2026-12-27T01:15:21-08:00 (PST). **Status:** Near-zero accuracy effect. [Commit 4564626](https://github.com/maxxie114/sentiment-transformer-experiment/commit/456462629b6a86a7aaff0e3dddc6752123fa8b72).

Aligned confidence averaged 79.82% dev, rotated confidence 79.78%, capped targets 79.74%, and gold-only replay 79.47%. The primary aligned-minus-rotated effect was +0.038 pp: 26 repairs and 25 regressions across three runs. Aligned targets consistently improved log loss relative to rotation, but gold-only replay still had the lowest mean log loss. This is a useful example of distinct outcomes: target assignment affected probability quality more clearly than hard-label accuracy. The single deterministic rotation was shared across seeds, so the experiment did not estimate an average over arbitrary rotations. No model was promoted.

**Primary records in this milestone:**

- [experiments/confidence_control_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/results-v1/README.md)

<a id="milestone-32"></a>

## A.32. Doubling contextual depth

**Integrated:** 2026-12-27T01:21:49-08:00 (PST). **Status:** Pre-fit capacity test. [Commit 0f57a09](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0f57a097312345c3d955652bff3807764933c832).

The next study increased the student from three to six Transformer blocks while holding training exposure and the main recipe fixed. More depth gives additional contextual computation but also more parameters and CPU work. The pre-fit document bound three candidate starts to the three old clean-replay controls. This was not a compute-matched comparison: it asked whether extra capacity was useful at equal data exposure. The result would require finishing and freezing all three candidates; synthetic feasibility and a published protocol were not enough to claim a gain.

**Primary records in this milestone:**

- [experiments/depth_six_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/README.md)
- [experiments/depth_six_v1/depth-v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/depth-v1/DESIGN.md)

<a id="milestone-33"></a>

## A.33. Six-block recovery at update 2,990

**Integrated:** 2026-12-27T01:59:42-08:00 (PST). **Status:** Operational interruption. [Commit 3615885](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3615885d20b11f94f1a2c648ac60beeebc106ce6).

The larger model exposed execution-window and recovery concerns. This milestone records a partial seed 503 state at update 2,990 and the preserved time ledger. It is an interruption record, not a scored endpoint or a new candidate selected at a favorable step. Recovery needed to preserve model, optimizer, RNG and schedule identity while charging the interrupted work appropriately. The later completion and result chapters show the outcome; this record explains why a long interval without a performance announcement did not necessarily mean no code or training activity occurred.

**Primary records in this milestone:**

- [experiments/depth_six_v1/recovery-503-step2990/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/README.md)

<a id="milestone-34"></a>

## A.34. Completing the first six-block seed

**Integrated:** 2026-12-27T02:12:57-08:00 (PST). **Status:** Training complete; not yet panel result. [Commit a24dae4](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a24dae4dd4ca7d5e9f056c6319a0c2a8bbebb86c).

Seed 503 reached its full endpoint with ledger verification. Completing one model was an operational milestone, but the comparison still required the other seeds and the joint evaluation rule. The record therefore does not supply a standalone selected score. Reporting this separately preserves the difference between a checkpoint existing, a run finishing and a scientific comparison being ready. It also avoids treating resumed work as a second independent experiment.

**Primary records in this milestone:**

- [experiments/depth_six_v1/completion-503/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/completion-503/README.md)

<a id="milestone-35"></a>

## A.35. Six blocks versus three: more cost, lower mean accuracy

**Integrated:** 2026-12-27T03:21:38-08:00 (PST). **Status:** Negative capacity result. [Commit 240defb](https://github.com/maxxie114/sentiment-transformer-experiment/commit/240defb23f1a42e6c63b02d515eb6a67e5f3962c).

Six blocks averaged 78.17% dev versus 79.47% for the three-block replay controls. The mean paired effect was −1.300 pp; one seed improved and two worsened. Recorded training-segment wall time rose from 3,273.24 to 5,860.40 seconds, approximately 1.79×. Extra depth therefore did not rescue this recipe. The context-coverage breakdown was supplementary and could not prove that missing vocabulary contexts caused all errors. The result did not establish that a GPU was required or that Transformers cannot do the task; it showed that simply adding contextual layers at the tested exposure was not a productive intervention.

**Primary records in this milestone:**

- [experiments/depth_six_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/results-v1/README.md)

<a id="milestone-36"></a>

## A.36. Separating token identity from teacher context

**Integrated:** 2026-12-27T03:30:09-08:00 (PST). **Status:** Training-only diagnostic and protocol. [Commit 065b027](https://github.com/maxxie114/sentiment-transformer-experiment/commit/065b027dcb10b0cadfacdf9113975a41918dc514).

Teacher hidden features can be predictable from token identity rather than context. A training-only lookup analysis found substantial token-specific structure in the projected teacher directions. The proposed intervention removed part of that type-specific direction from content-token targets, keeping the three-block student and other controls fixed. A cosine of 0.814 for a lookup versus 0.441 for a global mean was a geometry diagnostic, not a classification score. This chapter records the rationale and independent reconstruction of the target correction; the subsequent result determines whether it helped sentiment.

**Primary records in this milestone:**

- [experiments/type_context_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/README.md)
- [experiments/type_context_v1/type-context/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/type-context/DESIGN.md)

<a id="milestone-37"></a>

## A.37. First two type-context runs completed

**Integrated:** 2026-12-27T04:10:56-08:00 (PST). **Status:** Execution milestone. [Commit e917d65](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e917d650a317b190d88991aa099e69eb0d7a56bb).

The seed 503 and seed 509 candidates completed under the bounded schedule and verified execution records. These completions established that the new target construction could be trained, not that it improved accuracy. The third seed and full freeze were still required. The report preserves the execution chronology because partial completions, checkpoints and final panel results are different deliverables and should not be collapsed into a single success label.

**Primary records in this milestone:**

- [experiments/type_context_v1/training-503-509/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/training-503-509/README.md)

<a id="milestone-38"></a>

## A.38. Type-context correction fails to improve the mean

**Integrated:** 2026-12-27T04:36:06-08:00 (PST). **Status:** Negative representation intervention. [Commit 70c28e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70c28e8727b61f60e8b9071f49f994c409448374).

The corrected-target students averaged 79.24% dev versus 79.47% replay, a −0.229 pp difference. Seed 503 improved, while seeds 509 and 521 worsened; mean log loss increased from 0.6911 to 0.7249. The result does not show that contextual representations are unimportant. It shows that this particular subtraction of token-specific teacher directions did not improve the tested students. A high reconstruction cosine was not sufficient evidence that removing the reconstructable component would help. The source tables retain covered and absent-context slices as descriptive follow-up, without turning them into a causal explanation.

**Primary records in this milestone:**

- [experiments/type_context_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/results-v1/README.md)

<a id="milestone-39"></a>

## A.39. Vocabulary-only lexical priming before the task

**Integrated:** 2026-12-27T04:44:23-08:00 (PST). **Status:** Pre-fit optimization intervention. [Commit 43f0a33](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43f0a33c31bc41bfd00e7914ff309501dcdc0cf7).

The next idea moved some lexical learning earlier: align the student's input embeddings to the teacher before sentiment optimization competes with that objective. This changed the optimization schedule rather than adding new sentiment labels. The intended control kept the subsequent downstream exposure fixed, while the treatment incurred additional priming work. The design specified which parameters and teacher-derived features were used. No downstream accuracy belongs to this pre-fit milestone; later measurements show whether improved alignment mattered.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/prefit/README.md)
- [experiments/lexical_transfer_v1/prefit/lexical-prime/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/prefit/lexical-prime/DESIGN.md)

<a id="milestone-40"></a>

## A.40. Why the lexical objective looked poorly transferred

**Integrated:** 2026-12-27T04:48:00-08:00 (PST). **Status:** Training-only diagnostic. [Commit 873cac2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/873cac2389f19f4e83a097ca2351a7c9ea7d720d).

The diagnostic found near-perfect alignment on token IDs absent from clean training sentences, but much weaker alignment on the IDs actually used by the task. Final absent-ID cosine was about 0.996, while the occurrence-weighted overall replay cosine was about 0.372. This is consistent with competing task gradients on frequently used embeddings, but is not by itself a proof of the cause. A nearest-neighbor label-agreement probe of teacher embeddings was also training-derived, not held-out accuracy. These observations motivated priming and projection studies; they did not authorize replacing classifier performance with geometric similarity as the success metric.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/diagnostic/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/diagnostic/README.md)

<a id="milestone-41"></a>

## A.41. Lexical priming completes two seeds

**Integrated:** 2026-12-27T05:23:22-08:00 (PST). **Status:** Execution milestone. [Commit 4340bea](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4340bea844da76ac6aaeef1ccce17d8fd8ea3fd7).

The first two lexical-priming students completed their schedules and state checks. As with earlier partial panels, the source records are execution evidence rather than a result selected from two favorable seeds. The final comparison remained contingent on all planned endpoints and a joint freeze. This chapter retains the distinction between new training work and repeated analysis of old predictions.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/training-503-509/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/README.md)

<a id="milestone-42"></a>

## A.42. Full teacher embeddings versus a PCA projection

**Integrated:** 2026-12-27T05:50:45-08:00 (PST). **Status:** Training-fold linear diagnostic. [Commit 966c24e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/966c24e18fced509ac59845993c1e94206a05859).

A ridge readout on teacher-derived lexical features obtained 5,028/6,047 correct training-fold decisions using all 768 coordinates, compared with 4,954 using the leading 256 projection. The +1.224 pp difference motivated a full-coordinate transfer experiment. It was not a student Transformer accuracy result, and the teacher had upstream exposure. An independent numerical route reproduced the counts. The projected float 16 cache made the same decisions as its full-precision leading-component version, so this probe did not blame cache rounding. Feature informativeness and successful optimization into a neural student remained separate questions.

**Primary records in this milestone:**

- [experiments/lexical_transport_v1/readout/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/DESIGN.md)
- [experiments/lexical_transport_v1/readout/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/README.md)

<a id="milestone-43"></a>

## A.43. Priming and lexical transport: better geometry, limited accuracy

**Integrated:** 2026-12-27T05:55:43-08:00 (PST). **Status:** Small uncertain gains; exploratory high-water mark. [Commit f17cf9c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/f17cf9c96460cec8341110a42dc0677a3466790c).

Lexical priming nearly doubled occurrence-weighted final alignment, from roughly 0.372 to 0.731, but improved mean dev by only +0.344 pp to 79.82%; eight of nine net corrections came from one seed. A separate lexical-transport study updated four older L2-SP parents using leading 256 or full 768 teacher coordinates. Full transport averaged 84.002% versus 83.716% unchanged, while the leading projection averaged 84.060%. The leading-view old 467 endpoint reached 736/872, or 84.40%, the observed reused-dev high-water mark. Full coordinates did not outperform the projection on average despite the earlier linear probe. None of these observations justified a new independent accuracy claim or model recommendation.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/results-v1/README.md)
- [experiments/lexical_transport_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/prefit/README.md)
- [experiments/lexical_transport_v1/prefit/transport/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/prefit/transport/DESIGN.md)
- [experiments/lexical_transport_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/results-v1/README.md)

<a id="milestone-44"></a>

## A.44. A synthetic connective interaction the teacher understood

**Integrated:** 2026-12-27T06:00:05-08:00 (PST). **Status:** Behavioral screen passed. [Commit 9e5fd0a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9e5fd0aac217af8f5cf8f82fc4e8de763c10398c).

The project constructed counterbalanced training-derived clauses using “but” and “although.” Swapping positive and negative fragments keeps a token bag unchanged but changes their ordering and connective role. The teacher showed a mean interaction around +0.50682, versus +0.00304 for the older student. This established a teachable behavioral gap on the constructed inputs. The 4,532 strings had no human sentence labels, so the screen was not sentiment accuracy. It licensed a controlled transfer comparison under the recorded gate, not a claim that the teacher's synthetic preference was universally correct or that learning it would improve SST.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/screen/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/DESIGN.md)
- [experiments/clause_interaction_v1/screen/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/README.md)

<a id="milestone-45"></a>

## A.45. Transferring connective interaction with an ablated control

**Integrated:** 2026-12-27T06:04:29-08:00 (PST). **Status:** Pre-fit behavioral intervention. [Commit 8ef9099](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8ef9099205ff7ac2f1f0a9fa9a8329da92342caf).

The treatment would learn the teacher's full connective interaction, while the null control removed that interaction under the same replay structure. This sought to isolate the behavior that passed the preceding screen. Both continuations shared a parent and fixed optimization schedule. Reserved fragment combinations would test transfer within the construction process, and original dev would test whether the intervention helped the actual benchmark. The design did not assign fabricated human labels to the constructed clauses. The later outcome has to satisfy the natural-data comparison, not just reproduce a synthetic pattern.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/prefit/README.md)
- [experiments/clause_interaction_v1/prefit/clause-transfer/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/prefit/clause-transfer/DESIGN.md)

<a id="milestone-46"></a>

## A.46. The behavior transfers, but real-sentence accuracy declines

**Integrated:** 2026-12-27T06:14:12-08:00 (PST). **Status:** Behavioral success; classification failure. [Commit bc0d277](https://github.com/maxxie114/sentiment-transformer-experiment/commit/bc0d2778ceac9d2da95cc24db807dfde81bcb704).

On reserved combinations, the full-target students acquired a sizeable connective interaction, around 0.206 and 0.214, compared with a near-zero parent. Yet they averaged 81.42% original dev, below the null control's 81.77% and the unchanged parent's 83.37%. Full versus null was −0.344 pp; full versus parent was −1.950 pp. This is one of the clearest demonstrations that a targeted behavioral capability and aggregate benchmark accuracy can move in different directions. The result should not be called simply a success because the synthetic screen improved, nor simply “nothing learned”: the measured behavior changed, but it did not improve the intended classifier.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/results-v1/README.md)

<a id="milestone-47"></a>

## A.47. Cached error overlap and parameter displacement

**Integrated:** 2026-12-27T06:18:59-08:00 (PST). **Status:** Diagnostic; no new inference. [Commit 630f804](https://github.com/maxxie114/sentiment-transformer-experiment/commit/630f8046e3b2a5e5f6d60650f0f725d541ff61a7).

Two analyses examined already existing evidence. Across 43 distinct endpoints, the error-overlap audit showed substantial shared failures and strong correlation within the selected lineage;47 sentences were wrong for all compared models, but that is not an irreducible-error estimate. Separately, the clause study's parameter displacements were decomposed into shared movement and treatment contrasts. The common component accounted for 76.73% of mean squared displacement, and the full-minus-null directions agreed across shuffles with cosine 0.876. These are observations about errors and parameters, not a new model or a causal explanation. They motivated a fixed parent-centering construction rather than an open-ended parameter search.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/geometry/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/DESIGN.md)
- [experiments/clause_interaction_v1/geometry/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/README.md)
- [experiments/error_overlap_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/DESIGN.md)
- [experiments/error_overlap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md)

<a id="milestone-48"></a>

## A.48. Centering the learned contrast back on the parent

**Integrated:** 2026-12-27T06:22:29-08:00 (PST). **Status:** Negative primary result. [Commit a8cc38b](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a8cc38b9dc476a813af8cc3867a595cbed4d8701).

For each clause pair, the construction P + (T − N)/2 retained the full-versus-null parameter direction while moving its midpoint back to the unchanged parentP. The negative sign was a matched control. Positive-direction models recovered some accuracy relative to the damaged full continuations, but averaged 82.91%, still below the parent's 83.37%. The primary change was −0.459 pp. This illustrates why the comparator matters: recovering from a bad intervention is not an improvement over doing nothing. The fixed continuation rule failed, and the records call for stopping this direction rather than tuning its scale against the same dev set.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/center-prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-prefit/README.md)
- [experiments/clause_interaction_v1/center-prefit/center-source/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-prefit/center-source/DESIGN.md)
- [experiments/clause_interaction_v1/center-results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-results/README.md)

<a id="milestone-49"></a>

## A.49. Phrase containment exposes a weakness in internal evaluation

**Integrated:** 2026-12-27T06:25:26-08:00 (PST). **Status:** Training-only exposure audit. [Commit e57577a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be).

A full sentence omitted from fitting may still have long labeled fragments in the fit roster. Sparse count models compared keeping such exposure, removing it and dropping matched non-exposed examples. Retaining the relevant phrases under the matched placebo policy yielded 78.07% versus 75.19% for matched blocking, a +2.8775 pp difference on 6,047 training roots. This was an internal diagnostic, not official dev/test. Matching label and length narrowed the comparison but did not make all content or difficulty identical. The result motivated testing the same issue in the compact Transformer, where a much larger exposure effect appeared.

**Primary records in this milestone:**

- [experiments/training_span_audit_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/DESIGN.md)
- [experiments/training_span_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/README.md)

<a id="milestone-50"></a>

## A.50. A matched Transformer phrase-exposure experiment

**Integrated:** 2026-12-27T06:29:35-08:00 (PST). **Status:** Pre-fit structural test. [Commit 6791e35](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e).

The next protocol moved the exposure comparison into a small randomly initialized Transformer. Five training-root folds and two fixed starts would compare matched phrase retention and blocking with identical schedules. Its purpose was to measure sensitivity to related training inputs, not to seek a headline score on easier folds. The later result should therefore be interpreted as a controlled data-policy effect. A high retained-phrase score would not fulfill the independent 90% requirement, because the experiment intentionally preserves one form of exposure in that arm.

**Primary records in this milestone:**

- [experiments/training_span_transformer_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/prefit/README.md)
- [experiments/training_span_transformer_v1/prefit/span-net/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/prefit/span-net/DESIGN.md)

<a id="milestone-51"></a>

## A.51. The apparent 90% result is a phrase-exposure effect

**Integrated:** 2026-12-27T06:49:47-08:00 (PST). **Status:** Diagnostic success; not target achievement. [Commit d4576bd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0).

Retaining matched phrases produced 10,994/12,094 correct paired decisions, or 90.90%, while blocking produced 9,747/12,094, or 80.59%. The +10.311 pp effect was consistent across the two starts. The denominator represents 6,047 distinct training roots observed at two starts, not 12,094 independent examples. Gains increased with the length of the retained span. This result demonstrated that a seemingly impressive internal score could depend heavily on phrase exposure; it did not establish 90% generalization. The correct response was to improve split design, not to promote the retained-phrase checkpoint as the target model.

**Primary records in this milestone:**

- [experiments/training_span_transformer_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/results-v1/README.md)

<a id="milestone-52"></a>

## A.52. When the exposed phrase disagrees with the whole sentence

**Integrated:** 2026-12-27T06:55:30-08:00 (PST). **Status:** Mechanistic diagnostic. [Commit aee1c99](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aee1c99b8c574183f86799b1c51709fd3d0d8004).

A cached-prediction audit separated roots whose longest exchanged phrase agreed with their sentiment from those where it conflicted. For 5,373 agreeing roots, retention improved mean agreement from 82.27% to 94.82%. For 401 conflicting roots, it reduced agreement from 55.86% to 43.89%. Thus the overall benefit concealed a strong tendency toward phrase polarity, including when that polarity was wrong for the complete sentence. Agreement with the phrase label is not accuracy against the root label. This is a diagnostic association within the fixed exposure intervention, not proof that every individual prediction was caused by one phrase.

**Primary records in this milestone:**

- [experiments/training_span_transformer_v1/polarity-audit/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/DESIGN.md)
- [experiments/training_span_transformer_v1/polarity-audit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md)

<a id="milestone-53"></a>

## A.53. Character spelling features fail the ordinary-baseline gate

**Integrated:** 2026-12-27T06:58:34-08:00 (PST). **Status:** Screen rejected. [Commit ec06aad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ec06aad035136d7a5a2d442ff494e7cb46848fd5).

The spelling proposal combined WordPiece identity with character trigrams and compared real spelling with a rotated spelling map and ordinary count features. Real spelling produced 4,548/6,047 correct decisions versus 4,506 rotated and 4,546 ordinary counts. It beat the weakened rotation by 42 but ordinary counts by only 2, below the fixed 31-decision threshold. Three of four screen conditions passed, but the practical comparator failed. No neural spelling experiment followed. This is an important negative result: a mechanism can outperform a deliberately disrupted control without adding useful value over a simpler existing system.

**Primary records in this milestone:**

- [experiments/training_spelling_screen_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/DESIGN.md)
- [experiments/training_spelling_screen_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/README.md)

<a id="milestone-54"></a>

## A.54. Equalizing phrase-family influence

**Integrated:** 2026-12-27T07:01:53-08:00 (PST). **Status:** Pre-fit weighting rule. [Commit 3e6021c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3e6021c66f8cfbc42974dc6b6cce2710fae225c0).

The phrase-expansion roster gives some original sentence families more total influence than others. This protocol tested intact family-based loss weights against the same weights rotated within matched strata and an ordinary uniform baseline. The mechanism changes the relative training contribution of examples, not the evaluation labels. It was a one-fold pilot with two fixed starts, and it had to beat both controls before expansion. The next chapter records its failure, preventing this proposal from being mistaken for a successful data-balancing technique.

**Primary records in this milestone:**

- [experiments/training_family_weight_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/prefit/README.md)
- [experiments/training_family_weight_v1/prefit/family-weight/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/prefit/family-weight/DESIGN.md)

<a id="milestone-55"></a>

## A.55. Family weighting lowers loss but fails accuracy criteria

**Integrated:** 2026-12-27T07:05:19-08:00 (PST). **Status:** Negative pilot. [Commit 0c0cac3](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0c0cac3bf3081a675e21d0b73704a3edc2c4d5d5).

The intact weighting yielded 1,846/2,350 correct paired decisions, versus 1,857 rotated and 1,844 uniform. The main effect was −0.468 pp against rotation, and only +0.085 pp against uniform. Log loss improved, but the required accuracy comparisons did not. The treatment lost to rotation at both starts. This result did not justify changing the exponent, trying new permutations or repeatedly rescoring the same fold until a favorable version appeared. It also illustrates that lower log loss and more balanced training influence are not substitutes for the declared endpoint.

**Primary records in this milestone:**

- [experiments/training_family_weight_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/results/README.md)

<a id="milestone-56"></a>

## A.56. What would count as independent 90% evidence?

**Integrated:** 2026-12-27T07:10:41-08:00 (PST). **Status:** Planning calculation; no data collection. [Commit 948890e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/948890e74a5945fbd65f2ff2b228c582a4eb2dcf).

The program separately examined how many genuinely independent human-labeled units would be needed for a stronger 90% claim. For 1,000 independent binary units,900 correct gives an observed 90% but a one-sided 95% lower bound of 88.30%; the stronger threshold in the recorded calculation was 916 correct. The analysis also showed how clustering can invalidate a nominal independent-unit cutoff. These were planning calculations, not an evaluation and not a claim about the current model's true rate. No new independently annotated dataset was collected in this milestone. The distinction between observing 90% and supporting a population floor of 90% remained unresolved at shutdown.

**Primary records in this milestone:**

- [experiments/independent_evidence_planning_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/PLAN.md)
- [experiments/independent_evidence_planning_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/README.md)

<a id="milestone-57"></a>

## A.57. Sharing lexical structure inside a compact Transformer

**Integrated:** 2026-12-27T07:13:59-08:00 (PST). **Status:** Pre-fit parameterization. [Commit 7d0295e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/7d0295e2a009c23de7d463c5e0ed59e3378f09cc).

This proposal added a structured lexical-sharing mechanism to the small student and compared correctly aligned features with a rotated assignment. An ordinary student remained essential as a second control. The intended benefit was to share information across related token representations while retaining a standalone Transformer at inference. All conditions began from the designated starts; the study did not swap in a pretrained encoder. The subsequent pilot determines whether this architectural addition helped beyond avoiding the damage caused by deliberately wrong alignment.

**Primary records in this milestone:**

- [experiments/lexical_basis_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/README.md)
- [experiments/lexical_basis_v1/prefit/lexical-basis/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/lexical-basis/DESIGN.md)
- [experiments/lexical_basis_v1/prefit/lexical-basis/design_input.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/lexical-basis/design_input.md)

<a id="milestone-58"></a>

## A.58. Lexical sharing beats rotation, but not by enough over ordinary training

**Integrated:** 2026-12-27T07:19:05-08:00 (PST). **Status:** Screen rejected. [Commit 713472d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/713472d52c57a1c3686ae58a248b91224236dfe0).

Aligned sharing reached 1,851/2,350 correct decisions, versus 1,797 rotated and 1,844 ordinary. The +2.298 pp comparison with rotation looked substantial, but the gain over ordinary was only +0.298 pp, or 7 decisions. The fixed gate required 47 more than each comparator. The rotated model was itself 47 decisions below ordinary, which explains why the primary contrast alone would overstate usefulness. The architecture was not advanced. These are internal fold measurements with inherited segmentation, not a new SST benchmark or proof that lexical information cannot help in a different form.

**Primary records in this milestone:**

- [experiments/lexical_basis_v1/results/COVERAGE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/COVERAGE.md)
- [experiments/lexical_basis_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/README.md)

<a id="milestone-59"></a>

## A.59. A lexical teacher contains useful signal beyond the compact student

**Integrated:** 2026-12-27T07:29:25-08:00 (PST). **Status:** Positive diagnostic gate. [Commit 4a9514a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155).

The five-fold comparison fitted plain and log-count-ratio lexical classifiers and examined fixed equal-probability averages with existing student outputs. The ratio classifier alone reached 83.810% across 6,047 roots; ordinary students reached 80.594% across paired decisions; their average reached 82.752%. The average gained +2.158 pp over the student, but the lexical model alone remained stronger. This passed a gate for trying to teach that signal to a single Transformer. It did not establish that distillation would work, and the probability average was an ensemble diagnostic, not the desired standalone model.

**Primary records in this milestone:**

- [experiments/training_lexical_complement_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/prefit/README.md)
- [experiments/training_lexical_complement_v1/prefit/nb-complement/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/prefit/nb-complement/DESIGN.md)
- [experiments/training_lexical_complement_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/results/README.md)

<a id="milestone-60"></a>

## A.60. Nested lexical cross-fitting for a standalone student

**Integrated:** 2026-12-27T07:33:01-08:00 (PST). **Status:** Pre-fit transfer protocol. [Commit 59f6bdc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9).

The proposed solution generated lexical targets through inner cross-fitting inside each outer training roster, then trained a student with those probabilities and human labels. Aligned targets were compared with a matched within-stratum rotation and ordinary training. This targets the lesson from prior controls: useful signal should improve the ordinary model, not merely defeat a broken assignment. The teacher is locally fitted lexical machinery, not the imported neural sentiment teacher from the earlier phases. At inference, only the compact student is needed. The first experiment was a pilot on one previously inspected fold.

**Primary records in this milestone:**

- [experiments/nested_lexical_student_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/prefit/README.md)
- [experiments/nested_lexical_student_v1/prefit/nested-student/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/prefit/nested-student/DESIGN.md)

<a id="milestone-61"></a>

## A.61. Nested lexical supervision passes the pilot

**Integrated:** 2026-12-27T07:38:06-08:00 (PST). **Status:** Positive internal result. [Commit 5ab90ad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5ab90ad67a707bc23f84482186c55eadfc0fcf1d).

Aligned targets produced 1,888/2,350 correct decisions, or 80.340%, compared with 1,852 rotated and 1,844 ordinary. Gains were +1.532 pp and +1.872 pp, respectively, with both starts improving and the three fixed criteria passing. This was stronger evidence for trying replication than the earlier lexical-sharing result because it beat both relevant controls. It was still one previously inspected training fold, not independent validation or a release qualification. No high-80 s development score or 90% benchmark should be compared directly with this different query population.

**Primary records in this milestone:**

- [experiments/nested_lexical_student_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/results/README.md)

<a id="milestone-62"></a>

## A.62. Replicating across the other four folds

**Integrated:** 2026-12-27T07:45:31-08:00 (PST). **Status:** Pre-fit replication. [Commit 5434751](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5434751dbc3ecc568a87c6356d404b96e2be99ce).

The next protocol expanded the nested lexical comparison to folds 1–4, excluding the pilot from the replication result. Four folds, two starts and three conditions made 24 new student runs. The decision required gains at both pooled starts, at least +1 pp against each control, non-worse log loss and positive effects in at least three folds. This is a replication within the same corpus and structural policy, not independent collection. Defining the gate before these new fits made the subsequent pass meaningful, while leaving broader dependence and upstream segmentation limitations intact.

**Primary records in this milestone:**

- [experiments/nested_lexical_replication_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/README.md)
- [experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md)

<a id="milestone-63"></a>

## A.63. Nested lexical supervision replicates across four folds

**Integrated:** 2026-12-27T08:14:41-08:00 (PST). **Status:** Positive internal replication. [Commit 4b12a90](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b).

Aligned students reached 8,054/9,744 correct decisions, or 82.656%, versus 7,953 ordinary at 81.619% and 7,915 rotated at 81.229%. They were ahead in every fold–start comparison against both controls. Gains of +1.037 pp over ordinary and +1.427 pp over rotation passed the fixed rule, although the ordinary-baseline count threshold was exceeded by only 3 decisions. This was a genuine improvement in the tested internal comparison, contrary to the broad impression that the whole night produced no results. It still did not establish 90% independent SST accuracy. The later audits tested how much confidence to place in the gain under structural dependence.

**Primary records in this milestone:**

- [experiments/nested_lexical_replication_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/results/README.md)

<a id="milestone-64"></a>

## A.64. Does the gain mean imitation of one specific lexical rule?

**Integrated:** 2026-12-27T08:22:16-08:00 (PST). **Status:** Cached diagnostic; mechanism qualified. [Commit e224022](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e224022160b532f5096a3fb0729e37a88970c3c1).

The aligned student agreed more often with both the ratio lexical proxy and a plain lexical proxy. Most of its net movement toward the ratio proxy occurred where both lexical rules already agreed. On the 425 sentences where the proxies disagreed, preference for the ratio rule changed sign across starts. This did not establish that the ratio weighting itself was essential. The proxies were outer-fold classifiers, not the actual inner teachers that generated training targets. Their agreement with a student is a correspondence statistic, and following a wrong proxy can increase agreement while reducing accuracy. No new fit or forward pass was performed in this audit.

**Primary records in this milestone:**

- [experiments/nested_lexical_proxy_audit_v1/NEXT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/NEXT.md)
- [experiments/nested_lexical_proxy_audit_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/PLAN.md)
- [experiments/nested_lexical_proxy_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md)

<a id="milestone-65"></a>

## A.65. Keeping target values but changing their ranking

**Integrated:** 2026-12-27T08:25:13-08:00 (PST). **Status:** Pre-fit ordering comparison. [Commit 9ffb2b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9ffb2b02482f065bd0ddc7ea7ab831b224ac1c28).

To test whether the particular ratio-based assignment mattered, this design retained the existing target-value multiset while assigning it using a plain lexical ranking. It compared the resulting student against the ratio ordering, rotation and ordinary training. The manipulation had to change enough assignments before a neural comparison was admitted. This was not permission to search many rankings; it was a single fixed follow-up motivated by the proxy audit. Its result belongs to the next milestone.

**Primary records in this milestone:**

- [experiments/nested_plain_rank_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/prefit/README.md)
- [experiments/nested_plain_rank_v1/prefit/rank-code/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/prefit/rank-code/DESIGN.md)

<a id="milestone-66"></a>

## A.66. Plain ranking and ratio ranking essentially tie in observed accuracy

**Integrated:** 2026-12-27T08:29:54-08:00 (PST). **Status:** Negative improvement test. [Commit 1d0c866](https://github.com/maxxie114/sentiment-transformer-experiment/commit/1d0c8662970edacfc3aeef4395048242365610f2).

Plain ordering changed most target assignments yet produced 2,023/2,488 correct decisions against 2,024 for ratio ordering. The main effect was −0.040 pp, with an interval spanning both directions. It was not an equivalence proof: the two students exchanged many individual errors despite nearly identical totals. The plain order still beat rotation and exceeded ordinary by a small uncertain amount, but it did not improve the original nested recipe. No recipe or nominee change followed. The result narrows the mechanism claim without erasing the earlier aligned-target gain.

**Primary records in this milestone:**

- [experiments/nested_plain_rank_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/results/README.md)

<a id="milestone-67"></a>

## A.67. Where does nested supervision help: familiar versus novel word pairs?

**Integrated:** 2026-12-27T08:34:50-08:00 (PST). **Status:** Cached subgroup analysis. [Commit 84b8eda](https://github.com/maxxie114/sentiment-transformer-experiment/commit/84b8eda6ce17768d90fd02d17484e06b24d47b1e).

Training-root sentences were divided by the fraction of adjacent WordPiece pairs absent from fitting data. Aligned targets gained +1.457 pp over ordinary on the less-familiar half and +0.616 pp on the more-familiar half. The difference between these gains had an interval crossing zero. Balanced slices controlled some length and unseen-token differences, but remained retrospective diagnostics. The result showed that the observed gain was not confined to the easiest familiar-pair half; it did not prove a general compositional ability or that novelty caused the gain. Original dev and test were not reopened.

**Primary records in this milestone:**

- [experiments/training_pair_novelty_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/PLAN.md)
- [experiments/training_pair_novelty_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md)

<a id="milestone-68"></a>

## A.68. Connected components reveal residual structural dependence

**Integrated:** 2026-12-27T08:37:59-08:00 (PST). **Status:** Structural audit and new split design. [Commit 43605a7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43605a74026e17f1dd0199575c90d375c7b3b2f1).

The audit connected inputs by defined containment and equal-token-multiset rules. Among 4,872 replication query roots,8 had direct fit neighbors and 945 required a removed bridge to connect to fitting data;3,919 were in separate full components. The largest full component contained 4,386 inputs and 436 roots. These observations showed why local phrase purging need not eliminate every defined path through related inputs. A five-block whole-component split was then constructed without fitting new models. It reduced each fit roster to 52,968 rows and assigned components as indivisible groups. This was a stricter engineering definition of separation, not proof of semantic or review-level independence.

**Primary records in this milestone:**

- [experiments/training_component_feasibility_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/PLAN.md)
- [experiments/training_component_feasibility_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/README.md)

<a id="milestone-69"></a>

## A.69. Checking whether one component explains the replicated gain

**Integrated:** 2026-12-27T08:43:24-08:00 (PST). **Status:** Positive sensitivity result; not new validation. [Commit dfd65e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dfd65e85cb07407d85b1c2458b41cd815cc87a89).

The largest component contributed only 3 of the 101 net gains over ordinary. Removing its 368 query roots from the cached comparison left +1.088 pp; omitting any one represented component left a positive effect against both controls. Component resampling also retained positive intervals for these fixed fits. This strengthened the description of the original internal result: it was not driven entirely by one large group. It did not retroactively retrain the students under whole-component exclusion, prove a population minimum effect, or erase the structural paths identified in the preceding audit. Those questions required a new grouped experiment.

**Primary records in this milestone:**

- [experiments/training_component_sensitivity_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/PLAN.md)
- [experiments/training_component_sensitivity_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md)

<a id="milestone-70"></a>

## A.70. Whole-component grouping lowers lexical performance

**Integrated:** 2026-12-27T08:50:58-08:00 (PST). **Status:** Diagnostic loss under stricter rosters. [Commit dffd0dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dffd0dc11a2e12a8bcf54f9d309cc90727742b3c).

On the same 4,872 historical query roots, the ratio lexical model fell from 83.888% under historical purging to 82.512% under whole-component grouping, a −1.375 pp change. The plain lexical model also declined. On all 6,047 newly grouped query roots, the respective scores were 82.289% and 82.520%; these have a different denominator and should not be subtracted from the narrower historical figures. Both training membership and component structure changed, so the result does not isolate a single cause. It showed that the stricter split was meaningfully different and that optimistic internal performance could not simply be carried forward.

**Primary records in this milestone:**

- [experiments/training_grouped_lexical_v1/prefit/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/prefit/PLAN.md)
- [experiments/training_grouped_lexical_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/prefit/README.md)
- [experiments/training_grouped_lexical_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/results/README.md)

<a id="milestone-71"></a>

## A.71. Restoring rootless components recovers only part of the loss

**Integrated:** 2026-12-27T08:56:49-08:00 (PST). **Status:** Limited diagnostic recovery. [Commit e50d8b2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e50d8b2da2fedc06e0b884f7a09d1f983f714786).

The control restored inputs from components that contained no complete sentence root, while retaining the grouped query structure. The ratio classifier gained 17/6,047 decisions, or +0.281 pp, and plain gained 3. On the 4,872-root historical comparison, ratio recovered 19 of 67 lost decisions, or 28.36%, below the predeclared half-recovery target. Thus the reduced amount of unrelated rootless training material did not account for the whole grouped-split deficit under this intervention. These were lexical diagnostics, not new Transformer scores. The final student panel still needed its own execution and evaluation.

**Primary records in this milestone:**

- [experiments/training_rootless_control_v1/prefit/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/PLAN.md)
- [experiments/training_rootless_control_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/README.md)
- [experiments/training_rootless_control_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/results/README.md)

<a id="milestone-72"></a>

## A.72. Full grouped-student preflight: structurally ready, storage blocked

**Integrated:** 2026-12-27T09:01:34-08:00 (PST). **Status:** Engineering preflight; no real fit. [Commit 30daefc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/30daefcdcd11c7f633acd50d1b2cfbdfe4324640).

The planned panel comprised five outer blocks,25 inner teacher partitions, two starts and three conditions, for 30 students. Independent reconstruction checked the component boundaries and all 40 distinct epoch schedules. At this stage no real model was built or scored. Available storage was 1,067,802,624 bytes against an initial requirement of 1,458,500,000, so admission failed. Synthetic timing references could not substitute for current runtime measurements. This chapter must not be read as a training result; it explains the disk and recovery work needed before the later real launch.

**Primary records in this milestone:**

- [experiments/training_grouped_student_preflight_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/DESIGN.md)
- [experiments/training_grouped_student_preflight_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md)

<a id="milestone-73"></a>

## A.73. A complete grouped execution adapter

**Integrated:** 2026-12-27T09:08:45-08:00 (PST). **Status:** Synthetic engineering success. [Commit 3a5c1d7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3a5c1d7ad18034b3b931ebfbf2c5a95983bddea6).

The adapter implemented admission, cross-fitted targets, bounded fitting, recovery, joint freeze, scoring and independent arithmetic checks. A 600-sequence generated fixture exercised 25 synthetic teachers,30 tiny Transformers,360 optimizer steps and interruption after five arms. A separate artificial full-size decision panel tested the statistics at 36,282 decisions. Seventeen deliberately invalid scenarios were rejected. These were useful software tests, not real sentiment results. The original 1,062,786-parameter starts were verified, but the production fit occurred after this source milestone. The earlier synthetic refusal remained in the snapshot and is not the production admission record.

**Primary records in this milestone:**

- [experiments/training_grouped_student_adapter_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/README.md)
- [experiments/training_grouped_student_adapter_v1/RUNBOOK.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/RUNBOOK.md)

<a id="milestone-74"></a>

## A.74. Production training completes; cancellation, export and archival delivery

**Integrated:** 2026-12-27T10:40:21-08:00 (PST). **Status:** Completed and archived; accuracy unknown. [Commit ebf62d6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ebf62d67ba1bbbdd0b63fb111078308b07d82064).

The actual production run fit 25 lexical teachers, generated 264,840 target slots and completed all 30 compact Transformers at 1,104 updates each. Its recorded fit phase ended 2026-12-27 at 18:05:22 UTC, or 10:05:22 PST, after 1,372.799 seconds. The user stopped the program before joint freeze or scoring. Sixteen private recovery returns had been confirmed at the stop, distinct from the later verification of all 30 exported model identities. The final release preserves Safetensors, configuration, tokenizer and matching source. No winner was selected, and no accuracy may be assigned to this panel. PR 78 also recovered seven historical scripts missing from Git history. The archival action preserved results; it did not restart the research objective.

**Primary records in this milestone:**

- [docs/ARCHIVE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/ARCHIVE.md)
- [experiments/training_grouped_student_archive_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/README.md)

<a id="supplementary-tables"></a>

# Appendix B. Additional original result and configuration tables

These tables preserve reported candidates, per-seed outcomes, phase costs, diagnostics and design checks that would otherwise be compressed in a narrative. They are ordered by the source document’s first main-branch integration, then source path and line number. Each table links to its exact archived source and supplies the original section heading. **A table is not necessarily a new experiment or a new accuracy result.** Prospective design tables, resource checks, cosine similarities and synthetic tests retain their original meaning. Read the cited source and the corresponding chronology for scope and later corrections. Tables already reproduced identically in the narrative are omitted here; source hashes and the manifest still cover their records.


## B.001. Measured results

Source: [reports/RESULTS.md:5](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md#L5). First integrated 2026-12-26T01:16:24-08:00 (PST); final archived edition.

| Frozen representative | Parameters | Dev accuracy | Dev macro F1 | Test accuracy | Test macro F1 | Test accuracy Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 18,372 | 80.28% | 0.8026 | 81.33% | 0.8132 | 79.47%–83.05% |
| Scratch Transformer (`scratch-a-s17`) | 1,295,874 | 77.41% | 0.7739 | 78.64% | 0.7863 | 76.70%–80.46% |
| Fine-tuned Google BERT (`pretrained-a-s17`) | 4,386,178 | 81.65% | 0.8164 | 81.27% | 0.8125 | 79.42%–83.00% |


## B.002. Development study

Source: [reports/RESULTS.md:24](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md#L24). First integrated 2026-12-26T01:16:24-08:00 (PST); final archived edition.

| Run | Seed | LR | Dropout | Best epoch / run epochs | Dev acc. | Macro F1 | Train s | Peak process MiB | Stop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pretrained-a-s17` | 17 | 0.0005 | 0.1 | 2 / 5 | 81.65% | 0.8164 | 67.6 | 764.4 | early_stop |
| `pretrained-a-s29` | 29 | 0.0005 | 0.1 | 2 / 5 | 80.96% | 0.8096 | 46.7 | 775.6 | early_stop |
| `pretrained-a-s43` | 43 | 0.0005 | 0.1 | 3 / 6 | 81.31% | 0.8130 | 60.1 | 763.2 | early_stop |
| `pretrained-b-s17` | 17 | 0.0002 | 0.2 | 5 / 8 | 80.96% | 0.8096 | 100.2 | 770.4 | early_stop |
| `scratch-a-s17` | 17 | 0.002 | 0.15 | 9 / 10 | 77.41% | 0.7739 | 63.9 | 620.8 | complete |
| `scratch-a-s29` | 29 | 0.002 | 0.15 | 5 / 8 | 76.83% | 0.7683 | 45.5 | 609.0 | early_stop |
| `scratch-a-s43` | 43 | 0.002 | 0.15 | 3 / 6 | 75.34% | 0.7531 | 31.8 | 622.2 | early_stop |
| `scratch-b-s17` | 17 | 0.001 | 0.25 | 10 / 10 | 74.89% | 0.7482 | 53.9 | 611.9 | complete |


## B.003. Timing benchmark (24 training steps; not eligible)

Source: [reports/RESULTS.md:42](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md#L42). First integrated 2026-12-26T01:16:24-08:00 (PST); final archived edition.

| Run | Parameters | Examples/sec | Train seconds | Peak process MiB |
|---|---:|---:|---:|---:|
| `bench-pretrained-1` | 4,386,178 | 406.8 | 3.78 | 650.3 |
| `bench-pretrained-2` | 4,386,178 | 634.4 | 2.42 | 655.8 |
| `bench-scratch-1` | 1,295,874 | 684.3 | 2.24 | 513.2 |
| `bench-scratch-2` | 1,295,874 | 1168.8 | 1.31 | 515.0 |


## B.004. Authored behavior probes (not test examples)

Source: [reports/RESULTS.md:62](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md#L62). First integrated 2026-12-26T01:16:24-08:00 (PST); final archived edition.

| Probe | Text | Label | Uncalibrated score |
|---|---|---|---:|
| direct praise | The soundtrack was lovely and the lead made every quiet moment count. | negative | 0.519 |
| direct criticism | The plot wandered for two hours and gave me no reason to care. | negative | 0.908 |
| negation | I did not expect to like it, but I left smiling. | negative | 0.729 |
| mixed sentiment | The cast was wonderful; the story was a complete mess. | positive | 0.911 |
| sarcasm | Just what I wanted: ninety minutes of people explaining the plot to each other. | negative | 0.942 |
| neutral input | The film starts at seven. | negative | 0.946 |
| domain shift | My bank reversed the duplicate charge in five minutes. | negative | 0.957 |


## B.005. Prespecified CPU comparison

Source: [docs/reward_design.md:17](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/reward_design.md#L17). First integrated 2026-12-26T01:21:51-08:00 (PST); final archived edition.

| Arm | AdamW LR | KL coefficient | CE coefficient |
|---|---:|---:|---:|
| Unchanged original | — | — | — |
| Continued CE | 0.00003 | — | 1.0 (CE only) |
| Pure GRPO-style | 0.00003 | 0.05 | 0 |
| Pure GRPO-style, faster | 0.00010 | 0.10 | 0 |
| GRPO + CE anchor | 0.00003 | 0.05 | 0.5 |


## B.006. Matched final budget: 346 updates for every seed

Source: [reports/rft/RESULTS.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md#L9). First integrated 2026-12-26T01:21:51-08:00 (PST); final archived edition.

| Arm | Rollouts | Seed 17 | Seed 29 | Seed 43 | Mean accuracy | Mean macro-F1 | Δ frozen | Δ paired CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued CE | 43 | 77.52% | 77.52% | 77.64% | 77.56% | 77.55% | +0.15 pp | +0.00 pp |
| Pure GRPO-style | 43 | 76.95% | 76.95% | 76.95% | 76.95% | 76.94% | -0.46 pp | -0.61 pp |
| Pure GRPO-style, faster | 43 | 77.06% | 77.52% | 77.52% | 77.37% | 77.36% | -0.04 pp | -0.19 pp |
| GRPO + CE | 43 | 77.52% | 77.18% | 77.41% | 77.37% | 77.36% | -0.04 pp | -0.19 pp |


## B.007. Best shared dev milestone for each arm

Source: [reports/rft/RESULTS.md:18](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md#L18). First integrated 2026-12-26T01:21:51-08:00 (PST); final archived edition.

| Arm | Rollouts | Seed 17 | Seed 29 | Seed 43 | Mean accuracy | Mean macro-F1 | Δ frozen | Δ paired CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued CE | 43 | 77.52% | 77.52% | 77.64% | 77.56% | 77.55% | +0.15 pp | +0.00 pp |
| Pure GRPO-style | 33 | 77.41% | 77.18% | 77.18% | 77.26% | 77.25% | -0.15 pp | -0.15 pp |
| Pure GRPO-style, faster | 33 | 77.64% | 77.87% | 77.52% | 77.68% | 77.66% | +0.27 pp | +0.27 pp |
| GRPO + CE | 43 | 77.52% | 77.18% | 77.41% | 77.37% | 77.36% | -0.04 pp | -0.19 pp |


## B.008. Compute and optimization diagnostics

Source: [reports/rft/RESULTS.md:31](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md#L31). First integrated 2026-12-26T01:21:51-08:00 (PST); final archived edition.

| Arm | Mean train seconds/seed | Reward | Zero groups | KL | Entropy (nats) | Pre-clip grad norm | Pass 1 outside / active | Pass 2 outside / active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued CE | 8.79 | — | — | — | 0.0908 | 0.5258 | — / — | — / — |
| Pure GRPO-style | 10.84 | 96.73% | 88.12% | 0.01245 | 0.0754 | 0.6717 | 0.00% / 0.00% | 0.02% / 0.02% |
| Pure GRPO-style, faster | 11.49 | 97.62% | 93.69% | 0.02758 | 0.0394 | 0.4724 | 0.00% / 0.00% | 0.90% / 0.90% |
| GRPO + CE | 10.58 | 96.70% | 87.89% | 0.01186 | 0.0764 | 0.9018 | 0.00% / 0.00% | 0.02% / 0.02% |


## B.009. Complete candidates

Source: [reports/scratch-plus/RESULTS.md:7](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md#L7). First integrated 2026-12-26T11:28:27-08:00 (PST); final archived edition.

| Recipe | Seed | Best phase | Phase epoch | Dev correct | Dev accuracy | Dev macro-F1 | Parameters |
|---|---:|---|---:|---:|---:|---:|---:|
| roots | 17 | roots | 6 | 674/872 | 77.29% | 77.25% | 1,307,138 |
| expanded | 17 | consolidate | 3 | 710/872 | 81.42% | 81.38% | 1,307,138 |
| expanded | 29 | expanded | 2 | 708/872 | 81.19% | 81.16% | 1,307,138 |
| expanded | 43 | expanded | 1 | 717/872 | 82.22% | 82.19% | 1,307,138 |


## B.010. Phase results and compute

Source: [reports/scratch-plus/RESULTS.md:16](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md#L16). First integrated 2026-12-26T11:28:27-08:00 (PST); final archived edition.

| Run / phase | Epochs | Best dev | Final train acc. | Final dev acc. | Final dev CE | Train loop seconds |
|---|---:|---:|---:|---:|---:|---:|
| expanded-s17/consolidate | 4 | 81.42% | 98.60% | 81.31% | 0.549 | 12.3 |
| expanded-s17/expanded | 5 | 81.19% | 97.24% | 80.05% | 0.552 | 108.6 |
| expanded-s29/consolidate | 4 | 80.16% | 97.93% | 79.36% | 0.568 | 12.6 |
| expanded-s29/expanded | 4 | 81.19% | 96.47% | 79.59% | 0.545 | 80.7 |
| expanded-s43/consolidate | 4 | 81.88% | 96.41% | 81.88% | 0.505 | 12.0 |
| expanded-s43/expanded | 4 | 82.22% | 96.45% | 80.50% | 0.547 | 74.2 |
| roots-s17/roots | 10 | 77.29% | 99.88% | 76.83% | 0.837 | 43.9 |


## B.011. Secondary evaluation on previously used benchmark

Source: [reports/scratch-plus/RESULTS.md:39](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md#L39). First integrated 2026-12-26T11:28:27-08:00 (PST); final archived edition.

| Input slice | Errors / rows | Error rate |
|---|---:|---:|
| length:13-24 | 151/797 | 18.95% |
| length:25+ | 143/601 | 23.79% |
| length:<=12 | 65/423 | 15.37% |
| oov:no | 137/739 | 18.54% |
| oov:yes | 222/1082 | 20.52% |


## B.012. Dev screening and replication

Source: [reports/kd/RESULTS.md:11](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md#L11). First integrated 2026-12-26T12:53:38-08:00 (PST); final archived edition.

| Run | α | T | Seed | Best phase / epoch | Dev correct | Dev acc. | Dev macro-F1 | Updates | Update seconds |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| ce-s17 | 0 | 1 | 17 | consolidate / 3 | 710/872 | 81.42% | 0.8138 | 3,783 | 104.2 |
| kd-a0.25-t2-s17 | 0.25 | 2 | 17 | expanded / 2 | 714/872 | 81.88% | 0.8187 | 3,783 | 102.1 |
| kd-a0.5-t2-s17 | 0.5 | 2 | 17 | expanded / 2 | 714/872 | 81.88% | 0.8188 | 3,783 | 100.3 |
| kd-a0.75-t2-s17 | 0.75 | 2 | 17 | consolidate / 1 | 716/872 | 82.11% | 0.8204 | 3,783 | 99.9 |
| kd-a0.5-t4-s17 | 0.5 | 4 | 17 | consolidate / 3 | 714/872 | 81.88% | 0.8183 | 3,783 | 101.2 |
| kd-a0.75-t4-s17 | 0.75 | 4 | 17 | expanded / 4 | 723/872 | 82.91% | 0.8289 | 3,783 | 102.7 |
| ce-s29 | 0 | 1 | 29 | expanded / 2 | 708/872 | 81.19% | 0.8116 | 3,783 | 99.7 |
| kd-a0.75-t4-s29 | 0.75 | 4 | 29 | expanded / 5 | 717/872 | 82.22% | 0.8221 | 3,783 | 101.9 |
| ce-s43 | 0 | 1 | 43 | expanded / 1 | 717/872 | 82.22% | 0.8219 | 3,783 | 103.8 |
| kd-a0.75-t4-s43 | 0.75 | 4 | 43 | consolidate / 4 | 709/872 | 81.31% | 0.8126 | 3,783 | 101.3 |


## B.013. One secondary evaluation on the previously used original test

Source: [reports/kd/RESULTS.md:33](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md#L33). First integrated 2026-12-26T12:53:38-08:00 (PST); final archived edition.

| Model | Correct | Accuracy | Macro-F1 | Wilson 95% accuracy interval |
|---|---:|---:|---:|---|
| KD | 1456/1821 | 79.96% | 0.7994 | 78.06%–81.73% |
| Matched CE | 1462/1821 | 80.29% | 0.8028 | 78.40%–82.05% |
| Teacher | 1680/1821 | 92.26% | 0.9225 | 90.94%–93.40% |


## B.014. One secondary evaluation on the previously used original test

Source: [reports/kd/RESULTS.md:39](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md#L39). First integrated 2026-12-26T12:53:38-08:00 (PST); final archived edition.

| Paired comparison | Accuracy Δ (pp) | 95% paired bootstrap (pp) | A alone correct | B alone correct |
|---|---:|---|---:|---:|
| KD − CE | -0.33 | [-1.87, +1.21] | 99 | 105 |
| Teacher − KD | +12.30 | [+10.38, +14.22] | 292 | 68 |
| Teacher − CE | +11.97 | [+10.05, +13.89] | 288 | 70 |


## B.015. Every attempted run

Source: [reports/repr/RESULTS.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md#L9). First integrated 2026-12-26T14:20:35-08:00 (PST); final archived edition.

| Run | Status | Best phase / epoch | Internal acc. | SST dev acc. | Dev CE | Updates | Fit seconds |
|---|---|---|---:|---:|---:|---:|---:|
| feature-s17 | Complete | expanded / 6 | 92.94% | 80.16% | 0.728 | 5,082 | 829.7 |
| ce-s17 | Complete | root / 4 | 90.86% | 77.18% | 0.685 | 5,082 | 683.6 |
| logit-s17 | Complete | root / 2 | 90.74% | 77.98% | 0.821 | 5,082 | 660.4 |
| feature-s29 | Complete | expanded / 7 | 92.71% | 78.90% | 0.825 | 5,082 | 736.0 |
| ce-s29 | interrupted | — | — | — | — | — | — |
| ce-s29 | Complete | expanded / 7 | 90.97% | 78.90% | 0.607 | 5,082 | 675.6 |
| sst-replay-s17 | Complete | transfer / 1 | 92.71% | 81.42% | 0.753 | 586 | 89.6 |
| imdb-transfer-s17 | Complete | root / 2 | 92.94% | 81.65% | 0.678 | 586 | 122.6 |


## B.016. Frozen secondary evaluation

Source: [reports/repr/RESULTS.md:46](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md#L46). First integrated 2026-12-26T14:20:35-08:00 (PST); final archived edition.

| Frozen arm | Correct | Accuracy | Macro F1 | Wilson 95% accuracy interval |
|---|---:|---:|---:|---|
| ce | 1467/1821 | 80.56% | 0.8056 | 78.68%–82.31% |
| continuation | 1507/1821 | 82.76% | 0.8274 | 80.95%–84.42% |
| feature | 1488/1821 | 81.71% | 0.8170 | 79.87%–83.42% |
| logit | 1454/1821 | 79.85% | 0.7984 | 77.94%–81.63% |


## B.017. Frozen secondary evaluation

Source: [reports/repr/RESULTS.md:53](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md#L53). First integrated 2026-12-26T14:20:35-08:00 (PST); final archived edition.

| Contrast | Difference (pp) | 95% paired bootstrap (pp) | A alone correct | B alone correct |
|---|---:|---:|---:|---:|
| continuation − ce | +2.20 | [+0.55, +3.84] | 144 | 104 |
| continuation − feature | +1.04 | [+0.05, +2.03] | 54 | 35 |
| feature − ce | +1.15 | [-0.55, +2.80] | 133 | 112 |
| feature − logit | +1.87 | [+0.22, +3.51] | 133 | 99 |
| logit − ce | -0.71 | [-2.25, +0.82] | 96 | 109 |


## B.018. Original SST sentence Transformer: development only

Source: [reports/research/RESULTS.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md#L9). First integrated 2026-12-26T15:27:25-08:00 (PST); final archived edition.

| Fixed final arm | Original SST dev | Internal SST | Update wall seconds |
|---|---:|---:|---:|
| binary-replay | 81.42% (710/872) | 92.71% | 147.8 |
| anchored-replay | 80.96% (706/872) | 92.71% | 151.3 |
| ordinal-polar | 81.31% (709/872) | 92.59% | 145.0 |
| ordinal-all | 81.19% (708/872) | 92.48% | 141.4 |
| dropout-control | 81.77% (713/872) | 91.90% | 156.6 |
| paired-detokenization | 81.08% (707/872) | 91.90% | 150.9 |


## B.019. IMDb development: all candidates

Source: [reports/research/RESULTS.md:30](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md#L30). First integrated 2026-12-26T15:27:25-08:00 (PST); final archived edition.

| Run | Dev accuracy | BCE |
|---|---:|---:|
| word-tfidf-c2 | 91.25% | 0.2880 |
| word-tfidf-c8 | 91.61% | 0.2370 |
| word-nb-c2 | 92.03% | 0.2303 |
| word-nb-c8 | 92.54% | 0.2007 |
| word-nbneg-c2 | 92.45% | 0.2263 |
| word-nbneg-c8 | 93.00% | 0.1976 |
| char-tfidf-c2 | 89.74% | 0.2836 |
| char-tfidf-c8 | 90.12% | 0.2620 |
| char-nb-c2 | 90.03% | 0.2621 |
| char-nb-c8 | 90.19% | 0.2536 |
| lexical-blend-char-0.00 | 93.00% | 0.1976 |
| lexical-blend-char-0.35 | 92.87% | 0.2017 |
| lexical-blend-char-0.65 | 91.87% | 0.2183 |
| train-replay | 92.93% | 0.1957 |
| unlabeled-pseudo | 92.93% | 0.1972 |
| sparse seed 20261226, E1 | 92.19% | 0.2074 |
| hybrid seed 20261226, E1 | 92.06% | 0.2100 |
| sparse-reduced-lr, E1 | 92.06% | 0.2078 |
| sparse-oof-kd, E2 | 92.22% | 0.2122 |


## B.020. IMDb one-shot official review test

Source: [reports/research/RESULTS.md:60](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md#L60). First integrated 2026-12-26T15:27:25-08:00 (PST); final archived edition.

| Frozen arm | Dev | All IMDb test rows | Wilson 95% | Exact-no-known-overlap slice |
|---|---:|---:|---:|---:|
| classical: `word-nbneg-c8` | 93.00% | 91.97% (22,993/25,000) | 91.63%–92.30% | 91.91% (24,810) |
| neural: `sparse-oof-kd` | 92.22% | 91.76% (22,941/25,000) | 91.42%–92.10% | 91.73% (24,810) |


## B.021. IMDb one-shot official review test

Source: [reports/research/RESULTS.md:69](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md#L69). First integrated 2026-12-26T15:27:25-08:00 (PST); final archived edition.

| Review size | Classical | Neural |
|---|---:|---:|
| at most 128 words (n=6,735) | 92.16% | 92.50% |
| 129 to 320 words (n=13,426) | 92.04% | 91.63% |
| over 320 words (n=4,839) | 91.53% | 91.11% |


## B.022. Matched teacher-confidence sampling: SST development only

Source: [reports/confidence/RESULTS.md:7](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/confidence/RESULTS.md#L7). First integrated 2026-12-26T15:33:09-08:00 (PST); final archived edition.

| Arm | Original SST dev | Loss | Last internal | Checkpointed wall seconds |
|---|---:|---:|---:|---:|
| Starting random-origin feature model | 80.16% | 0.7278 | — | — |
| stratified-random | 81.08% (707/872) | 0.7253 | 92.48% | 166.8 |
| stratified-high-margin | 82.22% (717/872) | 0.6842 | 92.71% | 165.7 |


## B.023. Random initialization and additional unlabeled pretext data

Source: [reports/pretext/RESULTS.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/pretext/RESULTS.md#L9). First integrated 2026-12-26T15:59:17-08:00 (PST); final archived edition.

| Arm | Checkpoint | Train-internal accuracy | Original SST dev | Dev CE | Downstream checkpoint wall s |
|---|---|---:|---:|---:|---:|
| no-pretext | root E1 | 91.78% | 79.36% (692/872) | 0.7329 | 457.9 |
| unlabeled-pretext | expanded E3 | 91.32% | 79.36% (692/872) | 0.7178 | 470.4 |


## B.024. Exploratory development-only error slices

Source: [reports/pretext/RESULTS.md:22](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/pretext/RESULTS.md#L22). First integrated 2026-12-26T15:59:17-08:00 (PST); final archived edition.

| Slice | n | Incumbent | High margin | No pretext | Unlabeled pretext |
|---|---:|---:|---:|---:|---:|
| all_rows | 872 | 81.65% | 82.22% | 79.36% | 79.36% |
| contrast | 165 | 72.12% | 74.55% | 72.12% | 72.73% |
| long_21_plus | 392 | 78.32% | 80.36% | 75.00% | 76.02% |
| negation | 180 | 71.67% | 72.78% | 69.44% | 72.78% |
| short_to_10 | 144 | 88.19% | 86.81% | 85.42% | 89.58% |
| superlative_intensity | 89 | 83.15% | 85.39% | 79.78% | 78.65% |


## B.025. Train-tree structural ranking, original SST development only

Source: [reports/pretext/RESULTS.md:46](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/pretext/RESULTS.md#L46). First integrated 2026-12-26T15:59:17-08:00 (PST); final archived edition.

| Arm | Original SST dev | Frozen negation slice |
|---|---:|---:|
| shuffled-same-label-child | 81.19% (708/872) | 70.00% (126/180) |
| true-parent-child | 81.54% (711/872) | 72.22% (130/180) |


## B.026. Fresh evaluation candidates reviewed, not approved or opened

Source: [docs/research/SST_LOCAL_ORDER_PROVENANCE.md:11](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER_PROVENANCE.md#L11). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Candidate | Provenance and exclusion decision |
|---|---|
| [Cornell sentence polarity v1.0](https://www.cs.cornell.edu/people/pabo/movie-review-data/) | Its [README](https://www.cs.cornell.edu/people/pabo/movie-review-data/rt-polaritydata.README.1.0.txt) says these are Rotten Tomatoes snippets with polarity inferred from fresh/rotten tags. [SST](https://aclanthology.org/D13-1170/) shares this underlying source. Reject as an independent movie-sentence test. |
| [Movie Rationales data card](https://huggingface.co/datasets/eraser-benchmark/movie_rationales/blob/main/README.md) | Review labels with evidence spans, not sentence polarity, and the card declares unknown license. [The original rationales paper](https://aclanthology.org/N07-1033/) traces documents to the Pang/Lee IMDb review collection. Reject as an independent labeled SST-style sentence test. |
| Previously released SST/IMDb/Yelp | Already scored and sealed for ongoing tuning. Do not read, resample, edit or retest them. |
| This stage's authored scope pairs | Explicitly authored without corpus examples. Side/role changes via same-word swaps; paired behavior of the locked nominee and initial checkpoint only. Not a human-labeled benchmark. |


## B.027. Direction in a size-matched local adapter

Source: [reports/local-order/RESULTS.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md#L9). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Arm | Seed | Parameter count | SST dev | Dev negation | Dev contrast | Arm fit wall s |
|---|---:|---:|---:|---:|---:|---:|
| replay | 117 | 9,610,754 | 82.80% (722/872) | 134/180 | 104/141 | 120.1 |
| replay | 129 | 9,610,754 | 82.80% (722/872) | 134/180 | 104/141 | 115.3 |
| replay | 143 | 9,610,754 | 82.91% (723/872) | 134/180 | 105/141 | 119.1 |
| signed | 117 | 9,709,122 | 82.57% (720/872) | 134/180 | 106/141 | 132.5 |
| signed | 129 | 9,709,122 | 82.57% (720/872) | 134/180 | 105/141 | 126.4 |
| signed | 143 | 9,709,122 | 82.68% (721/872) | 134/180 | 105/141 | 127.7 |
| symmetric | 117 | 9,709,122 | 83.37% (727/872) | 136/180 | 105/141 | 136.4 |
| symmetric | 129 | 9,709,122 | 83.14% (725/872) | 135/180 | 106/141 | 133.4 |
| symmetric | 143 | 9,709,122 | 82.91% (723/872) | 133/180 | 106/141 | 132.5 |


## B.028. Direction in a size-matched local adapter

Source: [reports/local-order/RESULTS.md:24](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md#L24). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Paired contrast | Overall pp [95% interval] | Negation | Contrast |
|---|---:|---:|---:|
| replay_minus_initial | +0.61 pp [-0.15, +1.41] | +1.67 pp [-1.48, +5.00] | -0.47 pp [-2.84, +1.89] |
| signed_minus_initial | +0.38 pp [-0.57, +1.38] | +1.67 pp [-1.85, +5.37] | +0.24 pp [-2.84, +3.55] |
| signed_minus_replay | -0.23 pp [-0.88, +0.42] | +0.00 pp [-2.04, +2.04] | +0.71 pp [-1.42, +2.84] |
| signed_minus_symmetric | -0.54 pp [-1.22, +0.11] | -0.37 pp [-2.22, +1.85] | -0.24 pp [-2.13, +1.42] |
| symmetric_minus_initial | +0.92 pp [-0.19, +2.07] | +2.04 pp [-2.04, +6.11] | +0.47 pp [-2.84, +3.79] |
| symmetric_minus_replay | +0.31 pp [-0.57, +1.19] | +0.37 pp [-2.22, +3.15] | +0.95 pp [-1.42, +3.55] |


## B.029. Authored same-word-multiset scope probe

Source: [reports/local-order/RESULTS.md:39](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md#L39). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Model | Both labels right | Individual labels right | Orientation right |
|---|---:|---:|---:|
| incumbent | 8/96 | 98/192 | 56/96 |
| nominated | 8/96 | 99/192 | 55/96 |


## B.030. Confident teacher, difficult student (separate intervention)

Source: [reports/local-order/RESULTS.md:48](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md#L48). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Arm | Seed | SST dev | Dev CE | Arm fit wall s |
|---|---:|---:|---:|---:|
| stratified-random | 201 | 83.60% (729/872) | 0.5155 | 131.1 |
| stratified-random | 203 | 83.94% (732/872) | 0.5345 | 132.0 |
| student-disagreement | 201 | 81.08% (707/872) | 0.4329 | 127.1 |
| student-disagreement | 203 | 82.11% (716/872) | 0.4237 | 126.1 |


## B.031. Cost-light shared-lineage weight interpolation

Source: [reports/local-order/RESULTS.md:61](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md#L61). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Weight on confidence student | SST dev | Dev CE |
|---|---:|---:|
| 0.00 | 81.65% (712/872) | 0.6781 |
| 1.00 | 82.22% (717/872) | 0.6842 |


## B.032. Natural counterfactual train edits, weak sentence targets

Source: [reports/local-order/RESULTS.md:76](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md#L76). First integrated 2026-12-26T16:42:23-08:00 (PST); final archived edition.

| Arm | Seed | SST dev | Negation | Contrast |
|---|---:|---:|---:|---:|
| authentic-pair | 31 | 83.03% | 134/180 | 103/141 |
| authentic-pair | 47 | 83.49% | 137/180 | 103/141 |
| stratum-shuffled | 31 | 83.14% | 134/180 | 103/141 |
| stratum-shuffled | 47 | 83.37% | 135/180 | 105/141 |


## B.033. Experiment 1: matched dropout consistency

Source: [docs/research/SST_RDROP_RESULTS.md:11](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_RESULTS.md#L11). First integrated 2026-12-26T17:07:48-08:00 (PST); final archived edition.

| Seed | Two-pass control | R-Drop | R-Drop − control, percentage points (paired grouped bootstrap 95% interval) |
|---|---:|---:|---:|
| 401 | 731/872 (83.83%) | 731/872 (83.83%) | 0.00 [−0.34, +0.34] |
| 409 | 727/872 (83.37%) | 727/872 (83.37%) | 0.00 [−0.46, +0.46] |


## B.034. Experiment 2: adaptive frozen-self-anchor ablation

Source: [docs/research/SST_RDROP_RESULTS.md:21](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_RESULTS.md#L21). First integrated 2026-12-26T17:07:48-08:00 (PST); final archived edition.

| Seed | Gold-only | Reused self-anchor control | Gold-only − control, percentage points (paired grouped bootstrap 95% interval) |
|---|---:|---:|---:|
| 401 | 730/872 (83.72%) | 731/872 (83.83%) | −0.11 [−0.92, +0.69] |
| 409 | 727/872 (83.37%) | 727/872 (83.37%) | 0.00 [−0.69, +0.57] |


## B.035. Status and result

Source: [docs/research/SST_TEACHER_ROOT_ABLATION.md:8](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TEACHER_ROOT_ABLATION.md#L8). First integrated 2026-12-26T17:14:37-08:00 (PST); final archived edition.

| Seed | Original-teacher root targets | Frozen-student targets | Teacher minus student, percentage points (paired grouped bootstrap 95% interval) |
|---|---:|---:|---:|
| 401 | 726/872 (83.26%) | 731/872 (83.83%) | −0.57 [−1.26, +0.11] |
| 409 | 726/872 (83.26%) | 727/872 (83.37%) | −0.11 [−0.92, +0.69] |


## B.036. Summary

Source: [docs/research/SST_SUPCON_RESULTS.md:8](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RESULTS.md#L8). First integrated 2026-12-26T17:24:30-08:00 (PST); final archived edition.

| Seed | SupCon continuation | Reused two-pass control | SupCon − control, percentage points (paired normalized-sentence grouped bootstrap 95% interval) | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 401 | 729/872 (83.60%) | 731/872 (83.83%) | −0.23 [−0.57, 0.00] | 0 / 2 |
| 409 | 724/872 (83.03%) | 727/872 (83.37%) | −0.34 [−0.92, +0.23] | 2 / 5 |


## B.037. Matched results on repeatedly reused SST dev

Source: [docs/research/SST_INSTANCE_RESULTS.md:10](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RESULTS.md#L10). First integrated 2026-12-26T17:32:12-08:00 (PST); final archived edition.

| Seed | Instance continuation | Prior self-anchor control | Instance − control, percentage points (paired grouped 95% interval) | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 401 | 729/872 (83.60%) | 731/872 (83.83%) | −0.23 [−0.92, +0.34] | 3 / 5 |
| 409 | 733/872 (84.06%) | 727/872 (83.37%) | +0.69 [0.00, +1.38] | 8 / 2 |


## B.038. Summary

Source: [docs/research/SST_INSTANCE_REPLICATION_RESULTS.md:6](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RESULTS.md#L6). First integrated 2026-12-26T17:48:47-08:00 (PST); final archived edition.

| Seed | Instance loss | Sham | Instance − sham | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 419 | 728/872 (83.49%) | 728/872 (83.49%) | 0.00 pp | 5 / 5 |
| 421 | 731/872 (83.83%) | 729/872 (83.60%) | +0.23 pp | 6 / 4 |


## B.039. Matched results on the original repeatedly reused SST dev

Source: [docs/research/SST_INSTANCE_TRANSFER_RESULTS.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RESULTS.md#L9). First integrated 2026-12-26T18:00:47-08:00 (PST); final archived edition.

| Continuation seed | Instance objective | Sham | Instance − sham |
|---|---:|---:|---:|
| 431 | 688/872 (78.90%) | 688/872 (78.90%) | 0.00 pp |
| 433 | 686/872 (78.67%) | 689/872 (79.01%) | −0.34 pp |


## B.040. Main result

Source: [docs/research/SST_COMPOSITION_RESULTS.md:6](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RESULTS.md#L6). First integrated 2026-12-26T18:37:36-08:00 (PST); final archived edition.

| Continuation seed | True siblings | Swapped siblings | True − swapped | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 449 | 728/872 (83.49%) | 726/872 (83.26%) | +0.23 pp | 2 / 0 |
| 457 | 730/872 (83.72%) | 730/872 (83.72%) | 0.00 pp | 1 / 1 |


## B.041. Result and scope

Source: [docs/research/SST_PHRASE_TARGETS_RESULTS.md:6](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RESULTS.md#L6). First integrated 2026-12-26T18:52:14-08:00 (PST); final archived edition.

| Seed | Gold target | Teacher target | Gold − teacher | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 461 | 732/872 (83.94%) | 730/872 (83.72%) | +0.23 pp | 4 / 2 |
| 467 | 727/872 (83.37%) | 731/872 (83.83%) | −0.46 pp | 2 / 6 |


## B.042. Binary primary-model result

Source: [docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md:6](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md#L6). First integrated 2026-12-26T19:04:18-08:00 (PST); final archived edition.

| Seed | Mixture target | Existing teacher control | Mixture − teacher | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 461 | 727/872 (83.37%) | 730/872 (83.72%) | −0.34 pp | 0 / 3 |
| 467 | 726/872 (83.26%) | 731/872 (83.83%) | −0.57 pp | 0 / 5 |


## B.043. Post-run supplementary label-conflict audit

Source: [docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md:7](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md#L7). First integrated 2026-12-26T19:27:51-08:00 (PST); final archived edition.

| Selected cohort | Phrase keys with ≥1 neutral-labeled occurrence | Keys with one observed binary polarity and no neutral occurrence |
|---|---:|---:|
| Old original 1,206 | 27 | 1,179 |
| Old reduced 1,205 used in the comparison | 27 | 1,178 |
| Broad 1,205 used in the comparison | 0 | 1,205 |


## B.044. Primary result

Source: [docs/research/SST_PHRASE_COVERAGE_RESULTS.md:6](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RESULTS.md#L6). First integrated 2026-12-26T19:27:51-08:00 (PST); final archived edition.

| Continuation seed | Broad-source | Old-source | Broad − old | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 461 | 733/872 (84.06%) | 731/872 (83.83%) | +0.23 pp | 7 / 5 |
| 467 | 731/872 (83.83%) | 730/872 (83.72%) | +0.11 pp | 6 / 5 |


## B.045. Reused-dev result

Source: [docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md:6](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md#L6). First integrated 2026-12-26T19:48:09-08:00 (PST); final archived edition.

| Seed | Broad-source | Old-source | Broad − old | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 461 | 730/872 (83.72%) | 734/872 (84.17%) | −0.46 pp | 3 / 7 |
| 467 | 735/872 (84.29%) | 734/872 (84.17%) | +0.11 pp | 7 / 6 |


## B.046. Two-checkpoint weight averaging: exploratory result

Source: [docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md:5](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md#L5). First integrated 2026-12-26T20:04:12-08:00 (PST); final archived edition.

| Prior trajectory | Averaged model | Final checkpoint | Average − final | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| old, seed 461 | 730/872 | 734/872 | −0.46 pp | 2 / 6 |
| broad, seed 461 | 730/872 | 730/872 | 0.00 pp | 2 / 2 |
| old, seed 467 | 734/872 | 734/872 | 0.00 pp | 1 / 1 |
| broad, seed 467 | 734/872 | 735/872 | −0.11 pp | 1 / 2 |


## B.047. Pre-protocol train-state drift check

Source: [docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md:5](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md#L5). First integrated 2026-12-26T22:57:19-08:00 (PST); final archived edition.

| Prior endpoint | L2 distance from seed201 | `0.5 × 0.01 × distance²` |
|---|---:|---:|
| old-461 | 0.663566 | 0.00220160 |
| broad-461 | 0.625887 | 0.00195867 |
| old-467 | 0.651982 | 0.00212541 |
| broad-467 | 0.630674 | 0.00198875 |


## B.048. Additional diagnostics, not selection criteria

Source: [experiments/confidence_control_v1/results-v1/README.md:53](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/results-v1/README.md#L53). First integrated 2026-12-27T01:15:21-08:00 (PST); final archived edition.

| Measure | A · replay | B · capped | C · aligned | D · rotated |
|---|---:|---:|---:|---:|
| Mean confidence | 95.63% | 96.58% | 96.24% | 96.62% |
| Wrong at ≥95% confidence | 366 | 386 | 348 | 382 |
| Binary Brier score | 0.17978 | 0.18282 | 0.17789 | 0.18293 |


## B.049. CPU feasibility and budget

Source: [experiments/depth_six_v1/depth-v1/DESIGN.md:20](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/depth-v1/DESIGN.md#L20). First integrated 2026-12-27T01:21:49-08:00 (PST); final archived edition.

| Blocks | Estimated update time / seed | Cumulative peak MiB |
|---:|---:|---:|
| 3 · synthetic reference | 1,052.6 s | 1,436.64 |
| 4 | 1,288.6 s | 1,766.79 |
| **6 · selected for this comparison** | **1,843.6 s** | **2,158.33** |


## B.050. What happened

Source: [experiments/depth_six_v1/recovery-503-step2990/README.md:11](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/README.md#L11). First integrated 2026-12-27T01:59:42-08:00 (PST); final archived edition.

| Window | Start | Preserved result | Cumulative seconds charged |
|---|---|---|---:|
| [01](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/evidence/depth-01.log) | 01:18:59 | Step 230 committed. Worker killed, exit 137. Reservation 0002 left open. | 263.673 |
| [02](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/evidence/depth-02.log) | 01:24:13 | Restored step 230 with glibc allocation adjustments; killed before step 460. Reservation 0004 left open. | 446.838 |
| [03](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/evidence/depth-03.log) | 01:28:23 | Restored 230 with the installed jemalloc allocator. Committed 460 through 2,990. Planned boundary at 01:47:48, exit 0. | 1,573.609 |


## B.051. Accounting

Source: [experiments/depth_six_v1/completion-503/README.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/completion-503/README.md#L9). First integrated 2026-12-27T02:12:57-08:00 (PST); final archived edition.

| Item | Seconds |
|---|---:|
| Carry at update 2,990, including 360 seconds for two unclosed reservations | 1,573.608989 |
| Restore and setup | 4.912448 |
| Twelve training/checkpoint sections | 815.951664 |
| Final export | 0.119604 |
| **Total charged** | **2,394.592706** |
| **Remaining** | **5.407294** |


## B.052. Secondary diagnosis: absent training contexts are not the whole gap

Source: [experiments/depth_six_v1/results-v1/README.md:35](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/results-v1/README.md#L35). First integrated 2026-12-27T03:21:38-08:00 (PST); final archived edition.

| Context group | Sentences | Three-block accuracy | Six-block accuracy | Missed by all six endpoints |
|---|---:|---:|---:|---:|
| Every piece appeared in a training context | 560 | 81.25% | 80.48% | 42 |
| At least one missing-context piece | 312 | 76.28% | 74.04% | 34 |


## B.053. What was measured before fitting

Source: [experiments/type_context_v1/type-context/DESIGN.md:15](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/type-context/DESIGN.md#L15). First integrated 2026-12-27T03:30:09-08:00 (PST); final archived edition.

| Predictor of teacher direction, mean cosine | Layer 3 | Layer 6 |
|---|---:|---:|
| Single content-position mean | 0.4411 | 0.4620 |
| Token ID mean | 0.8139 | 0.5993 |
| Token ID and teacher's own predicted sign | 0.8202 | 0.8753 |
| Token ID mean, on root content only | 0.8019 | 0.5862 |


## B.054. Recorded costs and integrity

Source: [experiments/type_context_v1/training-503-509/README.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/training-503-509/README.md#L9). First integrated 2026-12-27T04:10:56-08:00 (PST); final archived edition.

| Seed | Updates | Snapshots / trace checks | Segment wall s | Process CPU s | Ledger s / 1,500 | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| [503](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/training-503-509/evidence/seed-503.json) | 5,082 | 18 / 25 | 1,099.58 | 2,175.47 | 1,114.81 | 1,655.88 |
| [509](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/training-503-509/evidence/seed-509.json) | 5,082 | 18 / 25 | 1,063.65 | 2,104.30 | 1,069.90 | 1,648.66 |


## B.055. Supplemental: where did the six-decision deficit occur?

Source: [experiments/type_context_v1/results-v1/README.md:32](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/results-v1/README.md#L32). First integrated 2026-12-27T04:36:06-08:00 (PST); final archived edition.

| WordPiece context group | Sentences | Replay | Type-context | Net decisions across seeds |
|---|---:|---:|---:|---:|
| Every piece appeared in clean training | 560 | 81.25% | 81.55% | +5 |
| At least one piece absent | 312 | 76.28% | 75.11% | −11 |


## B.056. Execution, checks and costs

Source: [experiments/type_context_v1/results-v1/README.md:43](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/results-v1/README.md#L43). First integrated 2026-12-27T04:36:06-08:00 (PST); final archived edition.

| Seed | Segment wall, s | Process CPU, s | Charged / 1,500 s | Peak process RSS, MiB |
|---|---:|---:|---:|---:|
| 503 | 1,099.58 | 2,175.47 | 1,114.81 | 1,655.88 |
| 509 | 1,063.65 | 2,104.30 | 1,069.90 | 1,648.66 |
| 521 | 1,267.15 | 2,503.44 | 1,273.83 | 1,647.07 |


## B.057. Optimization checks

Source: [experiments/lexical_transfer_v1/diagnostic/README.md:39](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/diagnostic/README.md#L39). First integrated 2026-12-27T04:48:00-08:00 (PST); final archived edition.

| Norm before clipping above 1 | Matched replay | Type-context |
|---|---:|---:|
| First expanded pass | 2,029/2,070 | 2,031/2,070 |
| Last expanded pass | 330/2,070 | 363/2,070 |
| All expanded passes | 9,227/14,490 | 9,617/14,490 |
| Gold-only root phase | 5/756 | 8/756 |


## B.058. Did the intervention reach the embeddings?

Source: [experiments/lexical_transfer_v1/training-503-509/README.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/README.md#L9). First integrated 2026-12-27T05:23:22-08:00 (PST); final archived edition.

| Seed | Task step 690 | End of expansion: 4,830 | Final: 5,082 |
|---|---:|---:|---:|
| 503 | 0.1542 → 0.7317 | 0.3632 → 0.7331 | 0.3623 → 0.7316 |
| 509 | 0.1761 → 0.7330 | 0.3939 → 0.7312 | 0.3935 → 0.7302 |


## B.059. Did the intervention reach the embeddings?

Source: [experiments/lexical_transfer_v1/training-503-509/README.md:16](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/README.md#L16). First integrated 2026-12-27T05:23:22-08:00 (PST); final archived edition.

| Seed | Charged wall / cap (s) | Training segments (s) | Segment CPU (s) | Peak RSS (MiB) | Above norm 1, expanded / roots |
|---|---:|---:|---:|---:|---:|
| [503](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/evidence/seed-503.json) | 1,078.07 / 1,500 | 1,074.98 | 2,130.97 | 1,621.91 | 3,228 / 8 |
| [509](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/evidence/seed-509.json) | 1,099.70 / 1,500 | 1,096.76 | 2,173.81 | 1,605.67 | 3,261 / 4 |


## B.060. Post-hoc coverage check

Source: [experiments/lexical_transfer_v1/results-v1/README.md:41](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/results-v1/README.md#L41). First integrated 2026-12-27T05:55:43-08:00 (PST); final archived edition.

| Group | Sentences | Replay | Primed | Net across three seeds |
|---|---:|---:|---:|---:|
| All pieces observed in clean training text | 560 | 81.25% | 81.01% | −4 |
| At least one piece absent | 312 | 76.28% | 77.67% | +13 |


## B.061. Execution and reproducibility

Source: [experiments/lexical_transfer_v1/results-v1/README.md:50](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/results-v1/README.md#L50). First integrated 2026-12-27T05:55:43-08:00 (PST); final archived edition.

| Seed | Training segment wall s | CPU s | Charged s / 1,500 | Peak process MiB | Norm >1, expansion / roots |
|---|---:|---:|---:|---:|---:|
| 503 | 1,074.98 | 2,130.97 | 1,078.07 | 1,621.91 | 3,228 / 8 |
| 509 | 1,096.76 | 2,173.81 | 1,099.70 | 1,605.67 | 3,261 / 4 |
| 521 | 1,115.46 | 2,209.61 | 1,121.63 | 1,638.12 | 3,182 / 3 |


## B.062. 4. What was held fixed

Source: [experiments/clause_interaction_v1/results-v1/README.md:54](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/results-v1/README.md#L54). First integrated 2026-12-27T06:14:12-08:00 (PST); final archived edition.

| Arm | Charged / 360 s | Segment process CPU s | Peak process MiB | Norm >1 / 284 |
|---|---:|---:|---:|---:|
| 557 null | 108.93 | 213.74 | 878.55 | 102 |
| 557 full | 108.47 | 213.33 | 885.70 | 208 |
| 563 full | 107.00 | 211.71 | 888.45 | 224 |
| 563 null | 120.25 | 237.42 | 888.45 | 105 |


## B.063. What repeated across shuffles?

Source: [experiments/clause_interaction_v1/geometry/README.md:20](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/README.md#L20). First integrated 2026-12-27T06:18:59-08:00 (PST); final archived edition.

| Terminal group | Coordinates | D cosine across shuffles | G share | A share |
|---|---:|---:|---:|---:|
| Position table | 16,384 | 0.937 | 74.23% | 21.62% |
| LayerNorm coefficients | 5,120 | 0.938 | 78.47% | 17.90% |
| Encoder block 1, excluding norms | 526,080 | 0.884 | 77.25% | 16.61% |
| Encoder block 2, excluding norms | 526,080 | 0.866 | 75.66% | 17.79% |
| Encoder block 3, excluding norms | 526,080 | 0.866 | 78.47% | 15.89% |
| Classifier linear layers | 197,378 | 0.902 | 74.18% | 21.19% |


## B.064. On the same 119 persistent misses

Source: [experiments/error_overlap_v1/README.md:23](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md#L23). First integrated 2026-12-27T06:18:59-08:00 (PST); final archived edition.

| Recipe | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| [Clean replay](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) | 82 | 18 | 14 | 5 |
| Edit | 78 | 24 | 14 | 3 |
| Anneal | 77 | 20 | 14 | 8 |
| [Confidence aligned](https://pub.hyperagent.com/api/published/pbf01MAVC9WM4_K9Z1EVYYJDZYY0JM/sst-confidence-results-v1.zip) | 77 | 24 | 11 | 7 |
| Confidence capped | 76 | 24 | 11 | 8 |
| Confidence rotated | 78 | 22 | 12 | 7 |
| [Six blocks](https://pub.hyperagent.com/api/published/pbf01MAVKGGMC_EGGBS19TYPV4A2N9/sst-depth-six-results-v1.zip) | 73 | 23 | 14 | 9 |
| [Type-context](https://pub.hyperagent.com/api/published/pbf01MAVQRSV5_VQV3G1YDPT6VG95J/sst-type-context-results-v1.zip) | 77 | 23 | 12 | 7 |
| [Lexical priming](https://pub.hyperagent.com/api/published/pbf01MAVVXX8F_ZBCJ5T0ERXTB8M1S/sst-lexical-prime-results-v1.zip) | 81 | 19 | 4 | 15 |


## B.065. Checking the effect of group size

Source: [experiments/error_overlap_v1/README.md:39](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md#L39). First integrated 2026-12-27T06:18:59-08:00 (PST); final archived edition.

| Comparison | Pairs | Mean disagreement | Mean common errors | Fixed-marginal reference | Mean error Jaccard |
|---|---:|---:|---:|---:|---:|
| Within 16 related endpoints | 120 | 2.03% | 132.48 | 22.90 | 0.883 |
| Among 27, same seed | 108 | 9.42% | 138.31 | 36.91 | 0.635 |
| Among 27, different seeds | 243 | 11.81% | 127.87 | 36.89 | 0.554 |
| Across blocks | 432 | 11.89% | 108.51 | 29.07 | 0.512 |


## B.066. 2. What survived of the synthetic behavior?

Source: [experiments/clause_interaction_v1/center-results/README.md:35](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-results/README.md#L35). First integrated 2026-12-27T06:22:29-08:00 (PST); final archived edition.

| Model | Mean I | Mean absolute distance to teacher I |
|---|---:|---:|
| Parent | +0.00516 | 0.50438 |
| Positive direction | +0.03635 | 0.47378 |
| Negative direction | −0.00273 | 0.51227 |
| Earlier full | +0.20993 | 0.33121 |
| Earlier null | −0.00635 | 0.51601 |


## B.067. Agreement with the complete sentence

Source: [experiments/training_span_transformer_v1/polarity-audit/README.md:30](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md#L30). First integrated 2026-12-27T06:55:30-08:00 (PST); final archived edition.

| Seed | Agreeing: correct, blocked → retained | Difference | Conflicting: correct, blocked → retained | Difference |
|---|---:|---:|---:|---:|
| 601 | 4,415 → 5,087 | +12.51 pp | 227 → 182 | −11.22 pp |
| 607 | 4,426 → 5,102 | +12.58 pp | 221 → 170 | −12.72 pp |


## B.068. Does the sign survive comparable phrase coverage?

Source: [experiments/training_span_transformer_v1/polarity-audit/README.md:37](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md#L37). First integrated 2026-12-27T06:55:30-08:00 (PST); final archived edition.

| Longest exchanged span / content length | Agreeing roots | Δ agreement | Conflicting roots | Δ agreement |
|---|---:|---:|---:|---:|
| Below 50%, nonzero | 407 | +4.91 pp | 90 | −3.89 pp |
| 50% to below 90% | 2,749 | +11.51 pp | 252 | −15.48 pp |
| At least 90% | 2,217 | +15.22 pp | 59 | −9.32 pp |


## B.069. Results

Source: [experiments/training_spelling_screen_v1/README.md:17](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/README.md#L17). First integrated 2026-12-27T06:58:34-08:00 (PST); final archived edition.

| Fold | Query roots | Excluded phrases | Fit rows | Counts | Rotated | Real | Real − rotated |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 8,172 | 56,863 | 869 | 860 | 873 | +13 |
| 1 | 1,244 | 8,248 | 56,718 | 950 | 948 | 941 | −7 |
| 2 | 1,205 | 7,780 | 57,225 | 909 | 894 | 906 | +12 |
| 3 | 1,209 | 8,037 | 56,964 | 892 | 888 | 903 | +15 |
| 4 | 1,214 | 8,133 | 56,863 | 926 | 916 | 925 | +9 |


## B.070. Sample planning, not predicted model performance

Source: [experiments/independent_evidence_planning_v1/README.md:24](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/README.md#L24). First integrated 2026-12-27T07:10:41-08:00 (PST); final archived edition.

| Assumed rate | First grid size | Required correct | Power | Expected candidates screened at 75% / 50% binary eligibility |
|---|---:|---:|---:|---:|
| 92% | 1,350 | 1,234 | 80.42% | 1,800 / 2,700 |
| 93% | 550 | 507 | 80.04% | about 733 / 1,100 |
| 95% | 250 | 234 | 87.50% | about 333 / 500 |


## B.071. Post-hoc coverage check

Source: [experiments/lexical_basis_v1/results/README.md:37](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/README.md#L37). First integrated 2026-12-27T07:19:05-08:00 (PST); final archived edition.

| Training roots | Distinct roots | Aligned | Rotated | Ordinary | Aligned − ordinary |
|---|---:|---:|---:|---:|---:|
| At least one absent ID | 346 | 535 / 692 | 503 / 692 | 536 / 692 | −1 |
| Every ID seen | 829 | 1,316 / 1,658 | 1,294 / 1,658 | 1,308 / 1,658 | +8 |


## B.072. All folds and starts

Source: [experiments/training_lexical_complement_v1/results/README.md:32](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/results/README.md#L32). First integrated 2026-12-27T07:29:25-08:00 (PST); final archived edition.

| Fold | Roots | Ratio correct | Plain correct | Student correct, two starts | Ratio average correct | Plain average correct | Primary Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 982 | 990 | 1,844 | 1,913 | 1,911 | +2.94 pp |
| 1 | 1,244 | 1,036 | 1,039 | 1,980 | 2,039 | 2,021 | +2.37 pp |
| 2 | 1,205 | 1,006 | 1,009 | 1,952 | 1,981 | 1,985 | +1.20 pp |
| 3 | 1,209 | 1,006 | 993 | 1,947 | 1,997 | 1,994 | +2.07 pp |
| 4 | 1,214 | 1,038 | 1,035 | 2,024 | 2,078 | 2,068 | +2.22 pp |


## B.073. Fixed cohorts

Source: [experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md#L9). First integrated 2026-12-27T07:45:31-08:00 (PST); final archived edition.

| Fold | Omitted training roots | Fit rows | Updates per fit | Fresh students |
|---|---:|---:|---:|---:|
| 1 | 1,244 | 56,718 | 1,184 | 6 |
| 2 | 1,205 | 57,225 | 1,196 | 6 |
| 3 | 1,209 | 56,964 | 1,188 | 6 |
| 4 | 1,214 | 56,863 | 1,188 | 6 |


## B.074. What is being compared

Source: [experiments/nested_lexical_proxy_audit_v1/README.md:13](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md#L13). First integrated 2026-12-27T08:22:16-08:00 (PST); final archived edition.

| Student | Correct / 9,744 | Accuracy | Gold log loss | Ratio agreement | Plain agreement |
|---|---:|---:|---:|---:|---:|
| Aligned | 8,054 | 82.656% | 0.39484 | 88.116% | 87.603% |
| Rotated | 7,915 | 81.229% | 0.43719 | 86.299% | 86.115% |
| Ordinary | 7,953 | 81.619% | 0.49173 | 86.197% | 85.971% |


## B.075. Every fold and both starts

Source: [experiments/nested_lexical_proxy_audit_v1/README.md:47](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md#L47). First integrated 2026-12-27T08:22:16-08:00 (PST); final archived edition.

| Fold | Roots | Proxy disagreements | Ratio vs rotated | Plain vs rotated | Ratio vs ordinary | Plain vs ordinary |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 107 | +12 / +32 | +10 / +14 | +18 / +29 | +14 / +11 |
| 2 | 1,205 | 116 | +15 / +31 | +17 / +25 | +10 / +32 | +22 / +28 |
| 3 | 1,209 | 111 | +19 / +29 | +23 / +7 | +22 / +23 | +24 / +5 |
| 4 | 1,214 | 91 | +8 / +31 | +22 / +27 | +19 / +34 | +37 / +18 |


## B.076. Every fold and both starts

Source: [experiments/nested_lexical_proxy_audit_v1/README.md:56](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md#L56). First integrated 2026-12-27T08:22:16-08:00 (PST); final archived edition.

| Control | Proxy | Net by start 601 / 607 | Both toward | Both away | Opposite changes |
|---|---|---:|---:|---:|---:|
| Rotated | Ratio | +54 / +123 | 63 | 30 | 22 |
| Rotated | Plain | +72 / +73 | 56 | 37 | 22 |
| Ordinary | Ratio | +69 / +118 | 50 | 24 | 24 |
| Ordinary | Plain | +97 / +62 | 46 | 28 | 24 |


## B.077. Confidence changed as well as hard decisions

Source: [experiments/nested_lexical_proxy_audit_v1/README.md:65](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md#L65). First integrated 2026-12-27T08:22:16-08:00 (PST); final archived edition.

| Student | Mean absolute margin | Cosine with ratio | Cosine with plain |
|---|---:|---:|---:|
| Aligned | 2.1969 | 0.90517 | 0.88502 |
| Rotated | 1.9006 | 0.83595 | 0.81349 |
| Ordinary | 3.0381 | 0.84304 | 0.81935 |


## B.078. Where the accuracy gains and losses occurred

Source: [experiments/nested_lexical_proxy_audit_v1/README.md:77](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md#L77). First integrated 2026-12-27T08:22:16-08:00 (PST); final archived edition.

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


## B.079. Student performance

Source: [experiments/training_pair_novelty_v1/README.md:30](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md#L30). First integrated 2026-12-27T08:34:50-08:00 (PST); final archived edition.

| Sample | Group | Decisions | Aligned correct | Ordinary correct | Rotated correct |
|---|---|---:|---:|---:|---:|
| Full | Less familiar | 4,872 | 3,889 (79.823%) | 3,818 (78.366%) | 3,784 (77.668%) |
| Full | More familiar | 4,872 | 4,165 (85.489%) | 4,135 (84.873%) | 4,131 (84.791%) |
| Balanced | Less familiar | 2,434 | 1,969 (80.896%) | 1,951 (80.156%) | 1,914 (78.636%) |
| Balanced | More familiar | 2,434 | 2,067 (84.922%) | 2,061 (84.675%) | 2,051 (84.265%) |


## B.080. Student performance

Source: [experiments/training_pair_novelty_v1/README.md:39](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md#L39). First integrated 2026-12-27T08:34:50-08:00 (PST); final archived edition.

| Sample | Group | Aligned | Ordinary | Rotated |
|---|---|---:|---:|---:|
| Full | Less familiar | 0.44455 | 0.57024 | 0.50115 |
| Full | More familiar | 0.34513 | 0.41323 | 0.37324 |
| Balanced | Less familiar | 0.42419 | 0.53563 | 0.48939 |
| Balanced | More familiar | 0.35289 | 0.42571 | 0.38158 |


## B.081. Variation by fold and initialization

Source: [experiments/training_pair_novelty_v1/README.md:71](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md#L71). First integrated 2026-12-27T08:34:50-08:00 (PST); final archived edition.

| Sample | Fold | Roots less / more | Ordinary less | Ordinary more | Rotation less | Rotation more |
|---|---:|---:|---:|---:|---:|---:|
| Full | 1 | 622 / 622 | +15 / +4 | -7 / -1 | +17 / +7 | -5 / +11 |
| Full | 2 | 602 / 603 | -5 / +14 | +7 / +6 | +16 / +16 | +5 / +1 |
| Full | 3 | 605 / 604 | +18 / +9 | +4 / +4 | +20 / +22 | +3 / +7 |
| Full | 4 | 607 / 607 | +16 / 0 | +9 / +8 | +9 / -2 | +3 / +9 |
| Balanced | 1 | 327 / 327 | +5 / 0 | -8 / -7 | +7 / -3 | -6 / 0 |
| Balanced | 2 | 303 / 303 | -7 / +3 | +4 / +2 | +8 / +8 | +6 / +3 |
| Balanced | 3 | 288 / 288 | +5 / +2 | +2 / +2 | +8 / +12 | -3 / +7 |
| Balanced | 4 | 299 / 299 | +8 / +2 | +7 / +4 | +10 / +5 | +2 / +7 |


## B.082. Split and evidence checks

Source: [experiments/training_pair_novelty_v1/README.md:86](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md#L86). First integrated 2026-12-27T08:34:50-08:00 (PST); final archived edition.

| Fold | Fit inputs | Distinct fit pairs | Boundary fraction | Boundary ties less / more |
|---|---:|---:|---:|---:|
| 1 | 56,718 | 67,245 | 5/16 | 2 / 10 |
| 2 | 57,225 | 67,310 | 1/3 | 37 / 17 |
| 3 | 56,964 | 67,191 | 1/3 | 58 / 1 |
| 4 | 56,863 | 67,356 | 8/25 | 1 / 5 |


## B.083. Historical contact after the purge

Source: [experiments/training_component_feasibility_v1/README.md:32](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/README.md#L32). First integrated 2026-12-27T08:37:59-08:00 (PST); final archived edition.

| Old fold | Queries | Direct | Via queries | Removed bridge | Two-edge subset | Separate |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 3 | 0 | 265 | 263 | 976 |
| 2 | 1,205 | 2 | 0 | 212 | 209 | 991 |
| 3 | 1,209 | 2 | 0 | 232 | 232 | 975 |
| 4 | 1,214 | 1 | 0 | 236 | 235 | 977 |


## B.084. Dependence among sentence roots

Source: [experiments/training_component_feasibility_v1/README.md:63](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/README.md#L63). First integrated 2026-12-27T08:37:59-08:00 (PST); final archived edition.

| Population | Unordered root pairs within an old fold | Across old folds | Total in same component |
|---|---:|---:|---:|
| All training roots | 19,704 | 77,898 | 97,602 |
| PR67 query roots | 17,290 | 51,888 | 69,178 |


## B.085. Where the original gain came from

Source: [experiments/training_component_sensitivity_v1/README.md:13](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md#L13). First integrated 2026-12-27T08:43:24-08:00 (PST); final archived edition.

| Control | Subset | Decisions | Repairs / regressions | Net 601 / 607 | Net total | Δ accuracy (pp) | Δ log loss |
|---|---|---:|---:|---:|---:|---:|---:|
| Rotation | All roots | 9,744 | 426 / 287 | +68 / +71 | +139 | +1.427 | -0.04235 |
| Rotation | Largest group | 736 | 29 / 25 | +4 / +0 | +4 | +0.543 | -0.04954 |
| Rotation | Remainder | 9,008 | 397 / 262 | +64 / +71 | +135 | +1.499 | -0.04177 |
| Ordinary | All roots | 9,744 | 384 / 283 | +57 / +44 | +101 | +1.037 | -0.09689 |
| Ordinary | Largest group | 736 | 22 / 19 | +5 / -2 | +3 | +0.408 | -0.07844 |
| Ordinary | Remainder | 9,008 | 362 / 264 | +52 / +46 | +98 | +1.088 | -0.09840 |


## B.086. Original standalone scores, not a new partition

Source: [experiments/training_component_sensitivity_v1/README.md:50](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md#L50). First integrated 2026-12-27T08:43:24-08:00 (PST); final archived edition.

| Subset | Roots | Aligned correct | Rotated correct | Ordinary correct |
|---|---:|---:|---:|---:|
| All roots | 4,872 | 8,054 (82.656%) | 7,915 (81.229%) | 7,953 (81.619%) |
| Largest group | 368 | 607 (82.473%) | 603 (81.929%) | 604 (82.065%) |
| Remainder | 4,504 | 7,447 (82.671%) | 7,312 (81.172%) | 7,349 (81.583%) |


## B.087. Original standalone scores, not a new partition

Source: [experiments/training_component_sensitivity_v1/README.md:58](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md#L58). First integrated 2026-12-27T08:43:24-08:00 (PST); final archived edition.

| Subset | Aligned | Rotated | Ordinary |
|---|---:|---:|---:|
| All roots | 0.39484 | 0.43719 | 0.49173 |
| Largest group | 0.38628 | 0.43582 | 0.46472 |
| Remainder | 0.39554 | 0.43731 | 0.49394 |


## B.088. Changes by original query cohort

Source: [experiments/training_grouped_lexical_v1/results/README.md:27](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/results/README.md#L27). First integrated 2026-12-27T08:50:58-08:00 (PST); final archived edition.

| Old cohort | Queries | Ratio net (pp) | Plain net (pp) |
|---|---:|---:|---:|
| 1 | 1,244 | -21 (-1.688) | -13 (-1.045) |
| 2 | 1,205 | -12 (-0.996) | -3 (-0.249) |
| 3 | 1,209 | -16 (-1.323) | -15 (-1.241) |
| 4 | 1,214 | -18 (-1.483) | -23 (-1.895) |
| Total | 4,872 | -67 (-1.375) | -54 (-1.108) |


## B.089. Changes by original query cohort

Source: [experiments/training_grouped_lexical_v1/results/README.md:37](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/results/README.md#L37). First integrated 2026-12-27T08:50:58-08:00 (PST); final archived edition.

| Old cohort | New 0 | New 1 | New 2 | New 3 | New 4 |
|---|---:|---:|---:|---:|---:|
| 1 | 255 | 232 | 232 | 266 | 259 |
| 2 | 236 | 232 | 258 | 245 | 234 |
| 3 | 227 | 259 | 253 | 228 | 242 |
| 4 | 264 | 254 | 242 | 220 | 234 |
| Total | 982 | 977 | 985 | 959 | 969 |


## B.090. Balanced counts did not imply balanced classes

Source: [experiments/training_grouped_lexical_v1/results/README.md:62](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/results/README.md#L62). First integrated 2026-12-27T08:50:58-08:00 (PST); final archived edition.

| New block | Positive fit rows | Fit share | Positive queries | Query share |
|---|---:|---:|---:|---:|
| 0 | 30,310 | 57.22% | 551 | 45.54% |
| 1 | 29,518 | 55.73% | 645 | 53.35% |
| 2 | 29,225 | 55.17% | 647 | 53.47% |
| 3 | 29,466 | 55.63% | 661 | 54.67% |
| 4 | 29,305 | 55.33% | 670 | 55.42% |


## B.091. Does keeping every rootless component help the grouped lexical baseline?

Source: [experiments/training_rootless_control_v1/prefit/README.md:7](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/README.md#L7). First integrated 2026-12-27T08:56:49-08:00 (PST); final archived edition.

| Block | Unchanged queries | Previously withheld rootless rows restored | New fit |
|---|---:|---:|---:|
| 0 | 1,210 | 4,482 | 57,450 |
| 1 | 1,209 | 3,381 | 56,349 |
| 2 | 1,210 | 3,511 | 56,479 |
| 3 | 1,209 | 3,382 | 56,350 |
| 4 | 1,209 | 3,319 | 56,287 |


## B.092. All five blocks

Source: [experiments/training_rootless_control_v1/results/README.md:51](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/results/README.md#L51). First integrated 2026-12-27T08:56:49-08:00 (PST); final archived edition.

| Block | Queries | Rows restored | Positive restored | New fit | Positive fit |
|---|---:|---:|---:|---:|---:|
| 0 | 1,210 | 4,482 | 2,674 | 57,450 | 32,984 |
| 1 | 1,209 | 3,381 | 2,062 | 56,349 | 31,580 |
| 2 | 1,210 | 3,511 | 2,227 | 56,479 | 31,452 |
| 3 | 1,209 | 3,382 | 2,065 | 56,350 | 31,531 |
| 4 | 1,209 | 3,319 | 2,026 | 56,287 | 31,331 |


## B.093. All five blocks

Source: [experiments/training_rootless_control_v1/results/README.md:59](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/results/README.md#L59). First integrated 2026-12-27T08:56:49-08:00 (PST); final archived edition.

| Block | View | Grouped correct | Restored correct | Repairs / regressions | Net | Δ accuracy (pp) | Δ loss |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Ratio | 960 | 962 | 17 / 15 | +2 | +0.165 | -0.00030 |
| 0 | Plain | 982 | 979 | 10 / 13 | -3 | -0.248 | -0.00192 |
| 1 | Ratio | 986 | 990 | 12 / 8 | +4 | +0.331 | -0.00307 |
| 1 | Plain | 998 | 999 | 12 / 11 | +1 | +0.083 | -0.00298 |
| 2 | Ratio | 1,029 | 1,027 | 9 / 11 | -2 | -0.165 | -0.00503 |
| 2 | Plain | 1,025 | 1,026 | 12 / 11 | +1 | +0.083 | -0.00384 |
| 3 | Ratio | 1,000 | 1,007 | 14 / 7 | +7 | +0.579 | -0.00100 |
| 3 | Plain | 980 | 980 | 17 / 17 | +0 | +0.000 | +0.00011 |
| 4 | Ratio | 1,001 | 1,007 | 17 / 11 | +6 | +0.496 | -0.00370 |
| 4 | Plain | 1,005 | 1,009 | 12 / 8 | +4 | +0.331 | -0.00442 |


## B.094. What is ready, and what is not

Source: [experiments/training_grouped_student_preflight_v1/README.md:9](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md#L9). First integrated 2026-12-27T09:01:34-08:00 (PST); final archived edition.

| Check | Status | Evidence |
|---|---|---|
| Five outer blocks | Passed | Both PR72 assignment algorithms agreed. All five sorted complements and ordered query digests matched. |
| 25 inner partitions | Passed | Rebuilding each fit graph independently matched restriction of the full graph. No component or qualifying edge crossed a teacher's fit/receiver boundary. |
| 30-arm schedule | Passed as a design | Five blocks × starts 601 and 607 × aligned, rotated and ordinary. All 40 epoch orders checked against an alternate implementation. |
| Start identities | Reference only | The original start commitments match across PR54, PR64 and PR66. The live tensors were **not** instantiated or compared. |
| Rotation | Structurally possible | At least 52,368 movable positions in each fit for any binary labeling. This does not verify different predicted probabilities or their displacement. |
| Time and memory | Historical screen only | A scaled earlier synthetic probe passes the reference calculation. No current training benchmark or peak training-memory claim. |
| Space | **Blocked** | 1,067,802,624 bytes free at the recorded snapshot; 1,458,500,000 required initially under the proposed staged check. |
| Launch and scoring | **Not provided** | This archive is not a trainer or authorization. Actual targets, label-based control maps, initial states, optimizer state checks and outcome code require a separate execution lock. |


## B.095. What the rotation check can establish without gold labels

Source: [experiments/training_grouped_student_preflight_v1/README.md:40](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md#L40). First integrated 2026-12-27T09:01:34-08:00 (PST); final archived edition.

| Block | Pools | Size one | Size two | Minimum movable | Maximum movable |
|---|---:|---:|---:|---:|---:|
| 0 | 558 | 32 | 31 | 52,379 | 52,936 |
| 1 | 565 | 43 | 35 | 52,368 | 52,925 |
| 2 | 560 | 39 | 24 | 52,384 | 52,929 |
| 3 | 558 | 38 | 27 | 52,383 | 52,930 |
| 4 | 561 | 38 | 20 | 52,387 | 52,930 |


## B.096. Optimizer schedule: the short batch is not necessarily last

Source: [experiments/training_grouped_student_preflight_v1/README.md:54](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md#L54). First integrated 2026-12-27T09:01:34-08:00 (PST); final archived edition.

| Block | Start | Short-batch steps, passes 1 / 2 / 3 / 4 | Padded positions per arm |
|---|---:|---|---:|
| 0 | 601 | 96 / 539 / 628 / 1004 | 3,325,272 |
| 0 | 607 | 156 / 426 / 699 / 976 | 3,324,408 |
| 1 | 601 | 190 / 535 / 577 / 984 | 3,325,896 |
| 1 | 607 | 63 / 394 / 742 / 846 | 3,328,896 |
| 2 | 601 | 227 / 540 / 665 / 884 | 3,322,896 |
| 2 | 607 | 80 / 442 / 696 / 858 | 3,333,264 |
| 3 | 601 | 17 / 299 / 697 / 935 | 3,317,424 |
| 3 | 607 | 231 / 354 / 720 / 1032 | 3,315,672 |
| 4 | 601 | 91 / 546 / 667 / 1003 | 3,318,072 |
| 4 | 607 | 11 / 469 / 781 / 879 | 3,321,552 |


## B.097. Inputs and locks

Source: [experiments/training_grouped_student_adapter_v1/RUNBOOK.md:11](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/RUNBOOK.md#L11). First integrated 2026-12-27T09:08:45-08:00 (PST); final archived edition.

| Flag | Input |
|---|---|
| `--student` | PR54 pre-fit folder containing the protocol and `span-net/` |
| `--lexical` | PR63 pre-fit folder containing `nb-complement/linear.py` |
| `--pilot` | PR64 pre-fit folder containing `nested-student/` |
| `--replication` | PR66 pre-fit folder containing `nr-code/` |
| `--structure` | PR72 folder with `aggregate.json` and graph helpers |
| `--preflight` | PR76 folder with `preflight.json`, `build_rosters.py` and contracts |
| `--reader` | PR71 folder with the content-only reader and anchors |
| `--sparse` | PR53 folder with `span_probe.py`, prior readout and design |
| `--sources` | Original PR27 `src/cpu_sentiment` package directory, not just `src` |
| `--execution` | Pinned helper directory with `engine.py`, `frozen_cache.py`, `paired_core.py`, `edit_screen.py` |
| `--cache` | Authorized private original clean training cache, only for the real gated CLI |
| `--out` | New absolute run path, with an existing parent |
| `--package`, `--package-sha`, `--pin` | Original adapter ZIP, externally verified archive SHA-256 and protocol SHA-256 |


<a id="source-register"></a>

# Appendix C. Source register and archival limits

All source paths below were read from the local checkout at the pinned revision and hashed during documentation assembly. The 180-document census covers Markdown under docs/, reports/ and experiments/ before this report was added. It includes design notes, results, corrections and recovery records; duplicate snapshot copies are retained in the register rather than counted as new experiments. It is not a count of trained models. Machine-readable metrics, source code and configurations remain linked from these records and from the report.

| Source document | First integrated, PST | Last changed, PST |
|---|---|---|
| [docs/experiment-protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/experiment-protocol.md) | 2026-12-26T00:54:31-08:00 | 2026-12-26T14:48:32-08:00 |
| [docs/DATA_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/DATA_CARD.md) | 2026-12-26T01:16:24-08:00 | 2026-12-26T12:53:38-08:00 |
| [docs/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/MODEL_CARD.md) | 2026-12-26T01:16:24-08:00 | 2026-12-26T12:53:38-08:00 |
| [reports/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md) | 2026-12-26T01:16:24-08:00 | 2026-12-26T01:16:24-08:00 |
| [reports/commands.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/commands.md) | 2026-12-26T01:16:24-08:00 | 2026-12-26T01:16:24-08:00 |
| [reports/local-review.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-review.md) | 2026-12-26T01:16:24-08:00 | 2026-12-26T01:16:24-08:00 |
| [reports/protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/protocol.md) | 2026-12-26T01:16:24-08:00 | 2026-12-26T01:16:24-08:00 |
| [docs/reward_design.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/reward_design.md) | 2026-12-26T01:21:51-08:00 | 2026-12-26T01:21:51-08:00 |
| [reports/rft/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md) | 2026-12-26T01:21:51-08:00 | 2026-12-26T01:21:51-08:00 |
| [reports/rft/local-review.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/local-review.md) | 2026-12-26T01:21:51-08:00 | 2026-12-26T01:21:51-08:00 |
| [docs/scratch-plus.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/scratch-plus.md) | 2026-12-26T11:28:27-08:00 | 2026-12-26T14:48:32-08:00 |
| [reports/scratch-plus/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md) | 2026-12-26T11:28:27-08:00 | 2026-12-26T11:28:27-08:00 |
| [docs/kd/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/MODEL_CARD.md) | 2026-12-26T12:53:38-08:00 | 2026-12-26T12:53:38-08:00 |
| [docs/kd/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/PROTOCOL.md) | 2026-12-26T12:53:38-08:00 | 2026-12-26T12:53:38-08:00 |
| [docs/kd/RELEASE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/RELEASE.md) | 2026-12-26T12:53:38-08:00 | 2026-12-26T12:53:38-08:00 |
| [reports/kd/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md) | 2026-12-26T12:53:38-08:00 | 2026-12-26T12:53:38-08:00 |
| [docs/repr/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/MODEL_CARD.md) | 2026-12-26T14:20:35-08:00 | 2026-12-26T14:20:35-08:00 |
| [docs/repr/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/PROTOCOL.md) | 2026-12-26T14:20:35-08:00 | 2026-12-26T14:20:35-08:00 |
| [reports/repr/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md) | 2026-12-26T14:20:35-08:00 | 2026-12-26T14:20:35-08:00 |
| [docs/research/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/MODEL_CARD.md) | 2026-12-26T15:27:25-08:00 | 2026-12-26T15:27:25-08:00 |
| [docs/research/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/PROTOCOL.md) | 2026-12-26T15:27:25-08:00 | 2026-12-26T15:27:25-08:00 |
| [reports/research/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md) | 2026-12-26T15:27:25-08:00 | 2026-12-26T15:27:25-08:00 |
| [reports/confidence/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/confidence/RESULTS.md) | 2026-12-26T15:33:09-08:00 | 2026-12-26T15:33:09-08:00 |
| [docs/research/SST_PRETEXT_NEXT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PRETEXT_NEXT.md) | 2026-12-26T15:59:17-08:00 | 2026-12-26T15:59:17-08:00 |
| [docs/research/SST_TREE_PAIR.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TREE_PAIR.md) | 2026-12-26T15:59:17-08:00 | 2026-12-26T15:59:17-08:00 |
| [reports/pretext/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/pretext/RESULTS.md) | 2026-12-26T15:59:17-08:00 | 2026-12-26T15:59:17-08:00 |
| [docs/research/SST_COUNTERFACTUAL_TRAIN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COUNTERFACTUAL_TRAIN.md) | 2026-12-26T16:42:23-08:00 | 2026-12-26T16:42:23-08:00 |
| [docs/research/SST_DISAGREEMENT_SAMPLING.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_DISAGREEMENT_SAMPLING.md) | 2026-12-26T16:42:23-08:00 | 2026-12-26T16:42:23-08:00 |
| [docs/research/SST_LOCAL_ORDER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER.md) | 2026-12-26T16:42:23-08:00 | 2026-12-26T16:42:23-08:00 |
| [docs/research/SST_LOCAL_ORDER_PROVENANCE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER_PROVENANCE.md) | 2026-12-26T16:42:23-08:00 | 2026-12-26T16:42:23-08:00 |
| [docs/research/SST_WEIGHT_PATH.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_WEIGHT_PATH.md) | 2026-12-26T16:42:23-08:00 | 2026-12-26T16:42:23-08:00 |
| [reports/local-order/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md) | 2026-12-26T16:42:23-08:00 | 2026-12-26T16:42:23-08:00 |
| [docs/research/RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/RECOVERY.md) | 2026-12-26T17:07:48-08:00 | 2026-12-26T17:05:21-08:00 |
| [docs/research/SST_RDROP_CONTINUATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_CONTINUATION.md) | 2026-12-26T17:07:48-08:00 | 2026-12-26T17:05:21-08:00 |
| [docs/research/SST_RDROP_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_RESULTS.md) | 2026-12-26T17:07:48-08:00 | 2026-12-26T17:05:21-08:00 |
| [docs/research/INDEPENDENT_SOURCE_ROSTER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/INDEPENDENT_SOURCE_ROSTER.md) | 2026-12-26T17:14:37-08:00 | 2026-12-26T17:11:50-08:00 |
| [docs/research/SST_TEACHER_ROOT_ABLATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TEACHER_ROOT_ABLATION.md) | 2026-12-26T17:14:37-08:00 | 2026-12-26T17:11:50-08:00 |
| [docs/research/TEACHER_ROOT_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/TEACHER_ROOT_RECOVERY.md) | 2026-12-26T17:14:37-08:00 | 2026-12-26T17:11:50-08:00 |
| [docs/research/SST_SUPCON_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RECOVERY.md) | 2026-12-26T17:24:30-08:00 | 2026-12-26T17:22:03-08:00 |
| [docs/research/SST_SUPCON_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RESULTS.md) | 2026-12-26T17:24:30-08:00 | 2026-12-26T17:22:03-08:00 |
| [docs/research/SST_SUPCON_ROOT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_ROOT.md) | 2026-12-26T17:24:30-08:00 | 2026-12-26T17:22:03-08:00 |
| [docs/research/SST_INSTANCE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RECOVERY.md) | 2026-12-26T17:32:12-08:00 | 2026-12-26T17:30:09-08:00 |
| [docs/research/SST_INSTANCE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RESULTS.md) | 2026-12-26T17:32:12-08:00 | 2026-12-26T17:30:09-08:00 |
| [docs/research/SST_INSTANCE_ROOT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_ROOT.md) | 2026-12-26T17:32:12-08:00 | 2026-12-26T17:30:09-08:00 |
| [docs/research/SST_INSTANCE_REPLICATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION.md) | 2026-12-26T17:48:47-08:00 | 2026-12-26T17:46:43-08:00 |
| [docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md) | 2026-12-26T17:48:47-08:00 | 2026-12-26T17:46:43-08:00 |
| [docs/research/SST_INSTANCE_REPLICATION_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RESULTS.md) | 2026-12-26T17:48:47-08:00 | 2026-12-26T17:46:43-08:00 |
| [docs/research/SST_INSTANCE_TRANSFER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER.md) | 2026-12-26T18:00:47-08:00 | 2026-12-26T17:58:03-08:00 |
| [docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md) | 2026-12-26T18:00:47-08:00 | 2026-12-26T17:58:03-08:00 |
| [docs/research/SST_INSTANCE_TRANSFER_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RESULTS.md) | 2026-12-26T18:00:47-08:00 | 2026-12-26T17:58:03-08:00 |
| [docs/research/SST_COMPOSITION_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RECOVERY.md) | 2026-12-26T18:37:36-08:00 | 2026-12-26T18:34:45-08:00 |
| [docs/research/SST_COMPOSITION_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RESULTS.md) | 2026-12-26T18:37:36-08:00 | 2026-12-26T18:34:45-08:00 |
| [docs/research/SST_COMPOSITION_TRIPLES.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_TRIPLES.md) | 2026-12-26T18:37:36-08:00 | 2026-12-26T18:34:45-08:00 |
| [docs/research/SST_PHRASE_TARGETS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS.md) | 2026-12-26T18:52:14-08:00 | 2026-12-26T18:49:28-08:00 |
| [docs/research/SST_PHRASE_TARGETS_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RECOVERY.md) | 2026-12-26T18:52:14-08:00 | 2026-12-26T18:49:28-08:00 |
| [docs/research/SST_PHRASE_TARGETS_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RESULTS.md) | 2026-12-26T18:52:14-08:00 | 2026-12-26T18:49:28-08:00 |
| [docs/research/SST_ENSEMBLE_TARGETS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS.md) | 2026-12-26T19:04:18-08:00 | 2026-12-26T19:01:47-08:00 |
| [docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md) | 2026-12-26T19:04:18-08:00 | 2026-12-26T19:01:47-08:00 |
| [docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md) | 2026-12-26T19:04:18-08:00 | 2026-12-26T19:01:47-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_AMENDMENT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_AMENDMENT.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_DESIGN.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_ERRATA.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_ERRATA.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RECOVERY.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_PHRASE_COVERAGE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RESULTS.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [reports/phrase-coverage/corrections/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/phrase-coverage/corrections/README.md) | 2026-12-26T19:27:51-08:00 | 2026-12-26T19:25:23-08:00 |
| [docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md) | 2026-12-26T19:48:09-08:00 | 2026-12-26T19:45:56-08:00 |
| [docs/research/SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md) | 2026-12-26T19:48:09-08:00 | 2026-12-26T19:45:56-08:00 |
| [docs/research/SST_SYMMETRIC_SCREEN_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RECOVERY.md) | 2026-12-26T19:48:09-08:00 | 2026-12-26T19:45:56-08:00 |
| [docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md) | 2026-12-26T19:48:09-08:00 | 2026-12-26T19:45:56-08:00 |
| [docs/research/SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md) | 2026-12-26T19:48:09-08:00 | 2026-12-26T19:45:56-08:00 |
| [reports/symmetric-screen/corrections/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/symmetric-screen/corrections/README.md) | 2026-12-26T19:48:09-08:00 | 2026-12-26T19:45:56-08:00 |
| [docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md) | 2026-12-26T20:04:12-08:00 | 2026-12-26T20:01:45-08:00 |
| [docs/research/SST_CHECKPOINT_AVERAGE_PROVENANCE_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_PROVENANCE_ERRATUM.md) | 2026-12-26T20:04:12-08:00 | 2026-12-26T20:01:45-08:00 |
| [docs/research/SST_CHECKPOINT_AVERAGE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RECOVERY.md) | 2026-12-26T20:04:12-08:00 | 2026-12-26T20:01:45-08:00 |
| [docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md) | 2026-12-26T20:04:12-08:00 | 2026-12-26T20:01:45-08:00 |
| [experiments/fresh_seed_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/README.md) | 2026-12-26T22:25:59-08:00 | 2026-12-26T21:56:32-08:00 |
| [experiments/fresh_seed_v1/study/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/study/DESIGN.md) | 2026-12-26T22:25:59-08:00 | 2026-12-26T21:56:32-08:00 |
| [docs/research/SST_FULL_ROOT_L2SP_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_L2SP_DESIGN.md) | 2026-12-26T22:57:19-08:00 | 2026-12-26T22:55:22-08:00 |
| [docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md) | 2026-12-26T22:57:19-08:00 | 2026-12-26T22:55:22-08:00 |
| [docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md) | 2026-12-26T22:57:19-08:00 | 2026-12-26T22:55:22-08:00 |
| [docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md) | 2026-12-26T22:57:19-08:00 | 2026-12-26T22:55:22-08:00 |
| [docs/research/SST_L2SP_RUNTIME.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_L2SP_RUNTIME.md) | 2026-12-26T22:57:19-08:00 | 2026-12-26T22:55:22-08:00 |
| [experiments/fresh_seed_v1/EVALUATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/EVALUATION.md) | 2026-12-26T23:00:28-08:00 | 2026-12-26T22:58:40-08:00 |
| [experiments/transfer_gap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/transfer_gap_v1/README.md) | 2026-12-26T23:42:40-08:00 | 2026-12-26T23:40:45-08:00 |
| [experiments/confidence_control_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/README.md) | 2026-12-27T00:01:55-08:00 | 2026-12-26T23:59:42-08:00 |
| [experiments/confidence_control_v1/confidence-v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/confidence-v1/DESIGN.md) | 2026-12-27T00:01:55-08:00 | 2026-12-26T23:59:42-08:00 |
| [experiments/fresh_seed_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/results-v1/README.md) | 2026-12-27T00:59:40-08:00 | 2026-12-27T00:57:29-08:00 |
| [experiments/confidence_control_v1/execution-lock-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/execution-lock-v1/README.md) | 2026-12-27T01:02:38-08:00 | 2026-12-27T01:01:05-08:00 |
| [experiments/confidence_control_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/results-v1/README.md) | 2026-12-27T01:15:21-08:00 | 2026-12-27T01:13:04-08:00 |
| [experiments/depth_six_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/README.md) | 2026-12-27T01:21:49-08:00 | 2026-12-27T01:20:16-08:00 |
| [experiments/depth_six_v1/depth-v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/depth-v1/DESIGN.md) | 2026-12-27T01:21:49-08:00 | 2026-12-27T01:20:16-08:00 |
| [experiments/depth_six_v1/recovery-503-step2990/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/README.md) | 2026-12-27T01:59:42-08:00 | 2026-12-27T01:56:44-08:00 |
| [experiments/depth_six_v1/completion-503/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/completion-503/README.md) | 2026-12-27T02:12:57-08:00 | 2026-12-27T02:10:18-08:00 |
| [experiments/depth_six_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/results-v1/README.md) | 2026-12-27T03:21:38-08:00 | 2026-12-27T03:18:38-08:00 |
| [experiments/type_context_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/README.md) | 2026-12-27T03:30:09-08:00 | 2026-12-27T03:28:08-08:00 |
| [experiments/type_context_v1/type-context/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/type-context/DESIGN.md) | 2026-12-27T03:30:09-08:00 | 2026-12-27T03:28:08-08:00 |
| [experiments/type_context_v1/training-503-509/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/training-503-509/README.md) | 2026-12-27T04:10:56-08:00 | 2026-12-27T04:08:24-08:00 |
| [experiments/type_context_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/results-v1/README.md) | 2026-12-27T04:36:06-08:00 | 2026-12-27T04:33:32-08:00 |
| [experiments/lexical_transfer_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/prefit/README.md) | 2026-12-27T04:44:23-08:00 | 2026-12-27T04:42:02-08:00 |
| [experiments/lexical_transfer_v1/prefit/lexical-prime/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/prefit/lexical-prime/DESIGN.md) | 2026-12-27T04:44:23-08:00 | 2026-12-27T04:42:02-08:00 |
| [experiments/lexical_transfer_v1/diagnostic/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/diagnostic/README.md) | 2026-12-27T04:48:00-08:00 | 2026-12-27T04:45:39-08:00 |
| [experiments/lexical_transfer_v1/training-503-509/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/README.md) | 2026-12-27T05:23:22-08:00 | 2026-12-27T05:20:51-08:00 |
| [experiments/lexical_transport_v1/readout/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/DESIGN.md) | 2026-12-27T05:50:45-08:00 | 2026-12-27T05:48:38-08:00 |
| [experiments/lexical_transport_v1/readout/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/README.md) | 2026-12-27T05:50:45-08:00 | 2026-12-27T05:48:38-08:00 |
| [experiments/lexical_transfer_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/results-v1/README.md) | 2026-12-27T05:55:43-08:00 | 2026-12-27T05:53:45-08:00 |
| [experiments/lexical_transport_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/prefit/README.md) | 2026-12-27T05:55:43-08:00 | 2026-12-27T05:53:45-08:00 |
| [experiments/lexical_transport_v1/prefit/transport/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/prefit/transport/DESIGN.md) | 2026-12-27T05:55:43-08:00 | 2026-12-27T05:53:45-08:00 |
| [experiments/lexical_transport_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/results-v1/README.md) | 2026-12-27T05:55:43-08:00 | 2026-12-27T05:53:45-08:00 |
| [experiments/clause_interaction_v1/screen/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/DESIGN.md) | 2026-12-27T06:00:05-08:00 | 2026-12-27T05:58:11-08:00 |
| [experiments/clause_interaction_v1/screen/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/README.md) | 2026-12-27T06:00:05-08:00 | 2026-12-27T05:58:11-08:00 |
| [experiments/clause_interaction_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/prefit/README.md) | 2026-12-27T06:04:29-08:00 | 2026-12-27T06:02:36-08:00 |
| [experiments/clause_interaction_v1/prefit/clause-transfer/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/prefit/clause-transfer/DESIGN.md) | 2026-12-27T06:04:29-08:00 | 2026-12-27T06:02:36-08:00 |
| [experiments/clause_interaction_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/results-v1/README.md) | 2026-12-27T06:14:12-08:00 | 2026-12-27T06:12:11-08:00 |
| [experiments/clause_interaction_v1/geometry/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/DESIGN.md) | 2026-12-27T06:18:59-08:00 | 2026-12-27T06:16:50-08:00 |
| [experiments/clause_interaction_v1/geometry/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/README.md) | 2026-12-27T06:18:59-08:00 | 2026-12-27T06:16:50-08:00 |
| [experiments/error_overlap_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/DESIGN.md) | 2026-12-27T06:18:59-08:00 | 2026-12-27T06:16:50-08:00 |
| [experiments/error_overlap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md) | 2026-12-27T06:18:59-08:00 | 2026-12-27T06:16:50-08:00 |
| [experiments/clause_interaction_v1/center-prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-prefit/README.md) | 2026-12-27T06:22:29-08:00 | 2026-12-27T06:20:42-08:00 |
| [experiments/clause_interaction_v1/center-prefit/center-source/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-prefit/center-source/DESIGN.md) | 2026-12-27T06:22:29-08:00 | 2026-12-27T06:20:42-08:00 |
| [experiments/clause_interaction_v1/center-results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-results/README.md) | 2026-12-27T06:22:29-08:00 | 2026-12-27T06:20:42-08:00 |
| [experiments/training_span_audit_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/DESIGN.md) | 2026-12-27T06:25:26-08:00 | 2026-12-27T06:23:37-08:00 |
| [experiments/training_span_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/README.md) | 2026-12-27T06:25:26-08:00 | 2026-12-27T06:23:37-08:00 |
| [experiments/training_span_transformer_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/prefit/README.md) | 2026-12-27T06:29:35-08:00 | 2026-12-27T06:27:44-08:00 |
| [experiments/training_span_transformer_v1/prefit/span-net/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/prefit/span-net/DESIGN.md) | 2026-12-27T06:29:35-08:00 | 2026-12-27T06:27:44-08:00 |
| [experiments/training_span_transformer_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/results-v1/README.md) | 2026-12-27T06:49:47-08:00 | 2026-12-27T06:48:04-08:00 |
| [experiments/training_span_transformer_v1/polarity-audit/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/DESIGN.md) | 2026-12-27T06:55:30-08:00 | 2026-12-27T06:54:08-08:00 |
| [experiments/training_span_transformer_v1/polarity-audit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md) | 2026-12-27T06:55:30-08:00 | 2026-12-27T06:54:08-08:00 |
| [experiments/training_spelling_screen_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/DESIGN.md) | 2026-12-27T06:58:34-08:00 | 2026-12-27T06:56:40-08:00 |
| [experiments/training_spelling_screen_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/README.md) | 2026-12-27T06:58:34-08:00 | 2026-12-27T06:56:40-08:00 |
| [experiments/training_family_weight_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/prefit/README.md) | 2026-12-27T07:01:53-08:00 | 2026-12-27T06:59:52-08:00 |
| [experiments/training_family_weight_v1/prefit/family-weight/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/prefit/family-weight/DESIGN.md) | 2026-12-27T07:01:53-08:00 | 2026-12-27T06:59:52-08:00 |
| [experiments/training_family_weight_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/results/README.md) | 2026-12-27T07:05:19-08:00 | 2026-12-27T07:03:59-08:00 |
| [experiments/independent_evidence_planning_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/PLAN.md) | 2026-12-27T07:10:41-08:00 | 2026-12-27T07:08:45-08:00 |
| [experiments/independent_evidence_planning_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/README.md) | 2026-12-27T07:10:41-08:00 | 2026-12-27T07:08:45-08:00 |
| [experiments/lexical_basis_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/README.md) | 2026-12-27T07:13:59-08:00 | 2026-12-27T07:12:05-08:00 |
| [experiments/lexical_basis_v1/prefit/lexical-basis/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/lexical-basis/DESIGN.md) | 2026-12-27T07:13:59-08:00 | 2026-12-27T07:12:05-08:00 |
| [experiments/lexical_basis_v1/prefit/lexical-basis/design_input.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/lexical-basis/design_input.md) | 2026-12-27T07:13:59-08:00 | 2026-12-27T07:12:05-08:00 |
| [experiments/lexical_basis_v1/results/COVERAGE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/COVERAGE.md) | 2026-12-27T07:19:05-08:00 | 2026-12-27T07:17:08-08:00 |
| [experiments/lexical_basis_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/README.md) | 2026-12-27T07:19:05-08:00 | 2026-12-27T07:17:08-08:00 |
| [experiments/training_lexical_complement_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/prefit/README.md) | 2026-12-27T07:29:25-08:00 | 2026-12-27T07:27:28-08:00 |
| [experiments/training_lexical_complement_v1/prefit/nb-complement/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/prefit/nb-complement/DESIGN.md) | 2026-12-27T07:29:25-08:00 | 2026-12-27T07:27:28-08:00 |
| [experiments/training_lexical_complement_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/results/README.md) | 2026-12-27T07:29:25-08:00 | 2026-12-27T07:27:28-08:00 |
| [experiments/nested_lexical_student_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/prefit/README.md) | 2026-12-27T07:33:01-08:00 | 2026-12-27T07:31:00-08:00 |
| [experiments/nested_lexical_student_v1/prefit/nested-student/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/prefit/nested-student/DESIGN.md) | 2026-12-27T07:33:01-08:00 | 2026-12-27T07:31:00-08:00 |
| [experiments/nested_lexical_student_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/results/README.md) | 2026-12-27T07:38:06-08:00 | 2026-12-27T07:36:27-08:00 |
| [experiments/nested_lexical_replication_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/README.md) | 2026-12-27T07:45:31-08:00 | 2026-12-27T07:43:12-08:00 |
| [experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md) | 2026-12-27T07:45:31-08:00 | 2026-12-27T07:43:12-08:00 |
| [experiments/nested_lexical_replication_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/results/README.md) | 2026-12-27T08:14:41-08:00 | 2026-12-27T08:12:54-08:00 |
| [experiments/nested_lexical_proxy_audit_v1/NEXT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/NEXT.md) | 2026-12-27T08:22:16-08:00 | 2026-12-27T08:20:30-08:00 |
| [experiments/nested_lexical_proxy_audit_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/PLAN.md) | 2026-12-27T08:22:16-08:00 | 2026-12-27T08:20:30-08:00 |
| [experiments/nested_lexical_proxy_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md) | 2026-12-27T08:22:16-08:00 | 2026-12-27T08:20:30-08:00 |
| [experiments/nested_plain_rank_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/prefit/README.md) | 2026-12-27T08:25:13-08:00 | 2026-12-27T08:22:57-08:00 |
| [experiments/nested_plain_rank_v1/prefit/rank-code/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/prefit/rank-code/DESIGN.md) | 2026-12-27T08:25:13-08:00 | 2026-12-27T08:22:57-08:00 |
| [experiments/nested_plain_rank_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/results/README.md) | 2026-12-27T08:29:54-08:00 | 2026-12-27T08:27:26-08:00 |
| [experiments/training_pair_novelty_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/PLAN.md) | 2026-12-27T08:34:50-08:00 | 2026-12-27T08:32:24-08:00 |
| [experiments/training_pair_novelty_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md) | 2026-12-27T08:34:50-08:00 | 2026-12-27T08:32:24-08:00 |
| [experiments/training_component_feasibility_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/PLAN.md) | 2026-12-27T08:37:59-08:00 | 2026-12-27T08:36:23-08:00 |
| [experiments/training_component_feasibility_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/README.md) | 2026-12-27T08:37:59-08:00 | 2026-12-27T08:36:23-08:00 |
| [experiments/training_component_sensitivity_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/PLAN.md) | 2026-12-27T08:43:24-08:00 | 2026-12-27T08:41:41-08:00 |
| [experiments/training_component_sensitivity_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md) | 2026-12-27T08:43:24-08:00 | 2026-12-27T08:41:41-08:00 |
| [experiments/training_grouped_lexical_v1/prefit/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/prefit/PLAN.md) | 2026-12-27T08:50:58-08:00 | 2026-12-27T08:49:29-08:00 |
| [experiments/training_grouped_lexical_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/prefit/README.md) | 2026-12-27T08:50:58-08:00 | 2026-12-27T08:49:29-08:00 |
| [experiments/training_grouped_lexical_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/results/README.md) | 2026-12-27T08:50:58-08:00 | 2026-12-27T08:49:29-08:00 |
| [experiments/training_rootless_control_v1/prefit/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/PLAN.md) | 2026-12-27T08:56:49-08:00 | 2026-12-27T08:54:28-08:00 |
| [experiments/training_rootless_control_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/README.md) | 2026-12-27T08:56:49-08:00 | 2026-12-27T08:54:28-08:00 |
| [experiments/training_rootless_control_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/results/README.md) | 2026-12-27T08:56:49-08:00 | 2026-12-27T08:54:28-08:00 |
| [experiments/training_grouped_student_preflight_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/DESIGN.md) | 2026-12-27T09:01:34-08:00 | 2026-12-27T08:59:07-08:00 |
| [experiments/training_grouped_student_preflight_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md) | 2026-12-27T09:01:34-08:00 | 2026-12-27T08:59:07-08:00 |
| [experiments/training_grouped_student_adapter_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/README.md) | 2026-12-27T09:08:45-08:00 | 2026-12-27T09:06:17-08:00 |
| [experiments/training_grouped_student_adapter_v1/RUNBOOK.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/RUNBOOK.md) | 2026-12-27T09:08:45-08:00 | 2026-12-27T09:06:17-08:00 |
| [docs/ARCHIVE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/ARCHIVE.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |
| [experiments/training_grouped_student_archive_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/README.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |
| [experiments/training_grouped_student_archive_v1/snapshot/custody-kit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/snapshot/custody-kit/README.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |
| [experiments/training_grouped_student_archive_v1/snapshot/gs-adapter-download/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/snapshot/gs-adapter-download/README.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |
| [experiments/training_grouped_student_archive_v1/snapshot/gs-adapter-download/RUNBOOK.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/snapshot/gs-adapter-download/RUNBOOK.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |
| [experiments/training_grouped_student_archive_v1/snapshot/gs-preflight-download/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/snapshot/gs-preflight-download/DESIGN.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |
| [experiments/training_grouped_student_archive_v1/snapshot/span-audit-download/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/snapshot/span-audit-download/DESIGN.md) | 2026-12-27T10:40:21-08:00 | 2026-12-27T10:37:47-08:00 |

## Artifact accounting boundaries

The final archive contains 30 model files, not 30 evaluated winners. The [historical bundle catalog](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/checkpoint-bundles.csv) and [140 local arm/endpoint groups](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/local-arm-inventory.csv) overlap with each other and with intermediate states. They cannot be added to infer a total of unique trained models. The archival audit recovered seven Python scripts previously present in public source archives but absent from Git history; see [provenance](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/archive/historical-source/provenance.json).

The published [final archive](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27) contains the 127,879,559-byte weights ZIP and 252,071-byte matching source ZIP. Both remote file digests were checked before publication. Bare Safetensors need the supplied custom Student definition and architecture config. Earlier public releases remain available; private optimizer/recovery objects were not made public. Unknown historical retention or missing per-run evidence is not filled in with invented results.

## Documentation review record

- Verified the 74 first-parent milestones and all 180 source-document identities at the cutoff.
- Verified literal full repository-path citations in the supplied draft against the tracked tree; converted exact file paths to immutable links.
- Checked the headline benchmark distinctions and selected numeric comparisons against source results, and copied supplementary tables directly from those files without changing their numbers.
- Reconciled the final source-asset name and publication verification with the actual release; added the IMDb pseudo-label/replay values available in the repository rather than describing them as unavailable.
- Kept historical activity-time and spending statements explicitly attributed to retained records. No live billing audit or new model evaluation was performed.
- Preserved the original documentation separately. This report does not overwrite model cards, locks, corrections, scores or earlier recommendations.

The editorial review is not a guarantee that every historical claim can be independently reproduced without the original environment and permitted inputs. Its purpose is to make those distinctions inspectable, not to erase them.

## Follow-up: December 29, 2026 UTC — joint sentence/review SFT and DPO

**Joint SST/IMDb adaptation:** [Matched SFT vs SFT + DPO](../../experiments/joint_sft_dpo_v1/README.md): selected joint_sft_dpo scores **87.88% IMDb**, **78.97% SST**, equal-dataset mean **83.43%**; 85% target not met.

The frozen pre-training protocol, complete 16-block trajectories, final selection and raw count verification are in the linked report. This continuation uses genuine SST training labels plus IMDb replay, and therefore supersedes the earlier zero-shot SST transfer interpretation for its new weights.

## Follow-up: December 29, 2026 UTC — frozen classical-teacher comparison

The original negation-aware n-gram teacher was scored without retraining on the same official tests as the joint Transformer. Its IMDb result reproduced exactly at 22,993/25,000 (91.9720%). SST scored 1,439/1,821 (79.0225%), just one more correct answer than the student. The teacher’s equal-dataset mean is 85.4973%, compared with the student’s 83.4258%. The student improved on its parent Transformer, but has not beaten the classical teacher. [Protocol, full metrics and verification](../../experiments/classical_teacher_joint_evaluation_v1/README.md).

## Follow-up: December 29, 2026 UTC — standalone phrase Transformer

**Phrase Transformer:** [Full results](../../experiments/phrase_set_transformer_v1/README.md): 91.96% IMDb, 79.90% SST; does not beat both teacher thresholds.

The strict objective is improvement on both IMDb and SST over the classical teacher. The linked report retains the complete imitation and supervised-refinement histories, stopping decisions and verification. It is a phrase-token Set Transformer with training-only teacher explanations and no classical model at inference.

## December 29, 2026 UTC: checkpoint-stability follow-up

Three prespecified neural weight averages failed the stronger validation gate (IMDb at least 2,873/3,078 and SST at least 702/872). The two strong-teacher averages each scored 2,869 IMDb / 701 SST; the six-checkpoint average scored 2,866 / 702. **No official-test evaluation occurred.** This does not change the preceding near-miss result. [Full validation-only record](../../experiments/phrase_checkpoint_stability_v1/README.md).

## December 29, 2026 UTC: phrase-dropout robustness follow-up

Two separately frozen 1,200-update continuations used 10% and 25% phrase-ID dropout. Each candidate averaged updates 600/900/1,200. Development counts were respectively **2,867 IMDb / 703 SST** and **2,868 IMDb / 703 SST**; both failed the required IMDb count of 2,873 (SST gate: 702). **No further official-test evaluation occurred.** Both candidates and all six checkpoints are retained. The teacher is training-only and is not part of inference. This adaptive follow-up does not change the preceding official scores or establish an improvement. [Protocol, validation metrics and recount](../../experiments/phrase_robustness_v1/README.md).

## December 29, 2026 UTC: common patterns, routed heads, and compression

A bounded five-arm Jetson study completed in 18.5 minutes (excluding interrupted preflights and packaging). All arms started from the same standalone phrase Transformer, used 1,000 updates and one weight average of updates 500/750/1,000. The control used real-data replay; patterns added 9,943 retained rule-labelled examples; experts added two input-routed heads on a shared backbone; combined used both; compression imitated the validation-selected combined model with one head. This did not merge independently pretrained backbones.

| Candidate | IMDb dev correct / 3,078 | SST dev correct / 872 | Authored-pattern diagnostic / 2,000 |
|---|---:|---:|---:|
| Starting model | 2,871 | 701 | 68.70% |
| control | 2868 | 701 | 69.00% |
| patterns | 2868 | 700 | 70.15% |
| experts | 2867 | 703 | 69.00% |
| combined | 2868 | 702 | 70.15% |
| compressed | 2868 | 701 | 70.20% |

No candidate passed the required 2,873 IMDb and 702 SST counts. **No official-test evaluation occurred and no model was promoted.** The existing 91.960% IMDb / 79.901% SST test record remains unchanged.

The pattern diagnostic improved to 70.20%, but that did not transfer to both real datasets. Routing favored the intended heads (mean SST-head weight about 0.817 on SST; IMDb-head weight about 0.92 on IMDb), yet heads agreed on 99.3–99.9% of predictions across the measured slices. They provided little complementary behavior. This lightweight trial does not rule out independently trained experts. Six contradictory phrase-token classes exposed lost distinctions, but only 12 training rows were affected; this alone does not establish the main cause of the remaining errors. Two technical preflights were retained: contradictory labels caused an initial stop, and dangling synthetic punctuation was corrected before candidate selection in a second attempt.

[Full protocol, diagnostics, independent recount and weights](../../experiments/common_pattern_experts_v1/README.md).

## December 29, 2026 UTC: experiment concluded by owner acceptance

The owner accepted the standalone phrase Transformer as a satisfactory practical match to the classical teacher and ended this research cycle. Final scores remain **91.960% IMDb / 79.9012% SST**, compared with teacher **91.972% / 79.0225%**. The exact accepted weights are preserved; no new training or official evaluation occurred for closeout. The three stability averages, two dropout arms and five pattern/expert/compression arms remain documented failures of their development gates. This is an accepted stopping point, not proof of a global optimum. [Consolidated final report, complete last-iteration tables and model download](../FINAL_RESULTS.md).

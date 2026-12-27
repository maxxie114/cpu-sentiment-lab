[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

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

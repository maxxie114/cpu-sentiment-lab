[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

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

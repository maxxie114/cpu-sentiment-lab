# Common sentiment patterns, specialists and compression

This bounded local Jetson study tests five fixed continuations from the same standalone phrase Transformer. The classical teacher is used only during training. No inference API, paid model or external compute was used.

## Design

Control replays existing real data. Patterns adds rule-labelled examples of direct evaluation, contrast, negation, changed expectations and irrelevant context in short/long forms. Experts uses two dense classifier heads sharing one attention backbone and learns input-based routing. Combined uses both. Compressed trains one head to imitate the better validation-ranked expert mixture. Each arm trains for 1,000 updates; its sole candidate averages updates 500, 750 and 1,000. This is a lightweight proof of concept, not a sparse large-scale MoE or a merge of independent pretrained backbones.

## Data-quality boundaries

Generated 10,000 training and 2,000 held-template diagnostic examples; retained **9943 / 2000**. Removed 6 contradictory token-equivalence classes (12 train and 0 diagnostic rows), plus duplicates. Both sides were excluded rather than assigning arbitrary labels to identical model inputs. Train and diagnostic exclusions are reported separately; synthetic scores are not independent evidence of real-world generalization. The fixed tokenizer loses order beyond trigrams and drops unknown phrases. Experts cannot recover information discarded at tokenization.

`test_data_used: false` in the generator audit refers to the official IMDb/SST tests. Synthetic labels were available during the token-ambiguity audit; these are authored diagnostics, not a secret or independent test set.

Templates and lexicons are authored, combinatorial and weakly labelled. They are not thousands of independent human judgments. Explicit final evaluations can create lexical shortcuts. Held-out templates share semantic families and vocabulary with training. Synthetic accuracy never selects the candidate for official testing.

The first preflight stopped on contradictory synthetic labels. A second attempt was interrupted to fix dangling punctuation after optional verdict removal. Neither selected a candidate or opened official tests. Their local records are preserved separately; the completed run uses the corrected generator and rejects all members of contradictory classes.

## Development results

Gate: at least **2,873/3,078 IMDb** and **702/872 SST** correct. Classical teacher: 2,863 / 693. Starting Transformer: 2,871 / 701.

| Arm | IMDb correct | SST correct | Pattern diagnostic | Both gates |
|---|---:|---:|---:|---|
| Starting Transformer | 2,871 | 701 | 68.70% | — |
| control | 2868 | 701 | 69.00% (1380/2000) | False |
| patterns | 2868 | 700 | 70.15% (1403/2000) | False |
| experts | 2867 | 703 | 69.00% (1380/2000) | False |
| combined | 2868 | 702 | 70.15% (1403/2000) | False |
| compressed | 2868 | 701 | 70.20% (1404/2000) | False |

Synthetic family and neutral-context-length slices are preserved in `results/results.json`. Candidate recipes and averaging were fixed before training. The compression teacher was chosen by the prespecified development rule; there was no within-arm endpoint selection.

## Pattern-family and length diagnostics

| Slice | Parent | Control | Patterns | Experts | Combined | Compressed |
|---|---:|---:|---:|---:|---:|---:|
| contrast | 71.00% | 71.50% | 72.00% | 71.50% | 71.75% | 71.75% |
| direct | 92.75% | 92.75% | 93.00% | 92.75% | 93.00% | 93.00% |
| expectation | 56.25% | 56.75% | 58.50% | 56.75% | 58.25% | 58.75% |
| irrelevant_context | 65.25% | 66.00% | 67.50% | 66.00% | 67.75% | 67.75% |
| negation | 58.25% | 58.00% | 59.75% | 58.00% | 60.00% | 59.75% |
| 0 neutral sentences | 68.79% | 68.93% | 69.53% | 68.93% | 69.82% | 69.67% |
| 12 neutral sentences | 70.57% | 71.32% | 73.42% | 71.32% | 73.42% | 73.57% |
| 2 neutral sentences | 66.72% | 66.72% | 67.48% | 66.72% | 67.17% | 67.33% |

Longer synthetic inputs are produced by neutral context padding; they are not substitutes for naturally written long reviews.

## Did the heads specialize?

The following post-training development diagnostic did not select or change any model. Expert 0 received additional SST supervision; expert 1 IMDb supervision. Inference always uses the learned mixture, never a known dataset ID.

| Arm / domain | Expert 0 correct | Expert 1 correct | Mixture correct | Mean gate 0 / 1 |
|---|---:|---:|---:|---|
| combined / imdb | 2867 | 2868 | 2868 | 0.081 / 0.919 |
| combined / sst | 702 | 703 | 702 | 0.817 / 0.183 |
| experts / imdb | 2867 | 2869 | 2867 | 0.079 / 0.921 |
| experts / sst | 703 | 703 | 703 | 0.817 / 0.183 |

Routing favored the intended heads, but their predictions agreed on 99.3–99.9% of examples across these slices. They developed little complementary behavior. This small shared-backbone trial does not rule out independently trained experts. The 12 contradictory training rows demonstrate some lost distinctions, but do not establish that tokenization explains most remaining errors.

## Official-test status

**No candidate passed both development gates. No official-test evaluation occurred.** The prior official scores remain 91.960% IMDb and 79.901% SST. These follow-ups have not established an improvement on both real datasets.

## Artifacts and limitations

All 15 endpoint checkpoints and five averaged candidates are retained. Arms match initialization, real-data replay and update counts, not total compute or parameter count. The specialist auxiliary losses are part of the intervention, so this does not isolate architecture from every loss change. The study uses one seed, reused development data and inherited teacher vocabulary/supervision. Synthetic gains alone are insufficient to promote a model. Existing released checkpoints remain available.

[Frozen plan](PLAN.md) · [Full metrics](results/results.json) · [Data audit](results/pattern-audit.json) · [Independent recount](results/recount.json)

[Download weights and evidence](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-common-pattern-experts-v1)

```bash
python experiments/common_pattern_experts_v1/test_model.py
python experiments/common_pattern_experts_v1/run.py --parent /path/to/phrase-run --out /path/to/new-run
python experiments/common_pattern_experts_v1/audit_routing.py --parent /path/to/phrase-run --run /path/to/new-run
# Only if nomination.json exists:
python experiments/common_pattern_experts_v1/finalize.py --parent /path/to/phrase-run --run /path/to/new-run --archive /path/to/archive
python experiments/common_pattern_experts_v1/report.py --parent /path/to/phrase-run --run /path/to/new-run
```

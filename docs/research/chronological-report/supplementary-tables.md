[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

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

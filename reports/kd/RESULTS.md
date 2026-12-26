# CPU distillation from a pretrained sentiment teacher

The paired interval crosses or touches zero: these data do not establish a reliable test-set gain over matched CE.

The fixed 66,955,010-parameter teacher reached **90.94% dev** (793/872, macro-F1 0.9093). The pinned [upstream card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13) reports about 91.3% dev. Our dev split uses the original sentence mirror and inherited raw text representations. The teacher is already pretrained and SST-2 fine-tuned; the students start with random weights and KD transfers pretrained knowledge.

Expanded training scored and cached **67,079 train rows**. The student training phases and all checkpoint opportunities were matched; root consolidation used CE only in both arms.

## Dev screening and replication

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

[Epoch curves](validation-curves.svg) · [all attempts](attempts.json) · [pre-test freeze](freeze.json).

- **KD:** three-seed dev mean 82.15% (sample SD 0.81 pp); median-ranked seed **29**, 82.22% dev, `expanded` epoch 5.
- **CE:** three-seed dev mean 81.61% (sample SD 0.54 pp); median-ranked seed **17**, 81.42% dev, `consolidate` epoch 3.

## One secondary evaluation on the previously used original test

Freeze SHA-256: `d7d25d5e3fac90174452557f30299cf7c532fb068a91fd77574c89674c5872f3`. The marker was emitted before downloading or loading test files.

| Model | Correct | Accuracy | Macro-F1 | Wilson 95% accuracy interval |
|---|---:|---:|---:|---|
| KD | 1456/1821 | 79.96% | 0.7994 | 78.06%–81.73% |
| Matched CE | 1462/1821 | 80.29% | 0.8028 | 78.40%–82.05% |
| Teacher | 1680/1821 | 92.26% | 0.9225 | 90.94%–93.40% |

| Paired comparison | Accuracy Δ (pp) | 95% paired bootstrap (pp) | A alone correct | B alone correct |
|---|---:|---|---:|---:|
| KD − CE | -0.33 | [-1.87, +1.21] | 99 | 105 |
| Teacher − KD | +12.30 | [+10.38, +14.22] | 292 | 68 |
| Teacher − CE | +11.97 | [+10.05, +13.89] | 288 | 70 |

The historical [scratch-plus result](../scratch-plus/RESULTS.md) was 80.29% test (81.42% median dev); historical fine-tuned [BERT-Tiny](../RESULTS.md) was 81.27% test. Those are descriptive comparisons, not attribution. The paired comparison to the matched CE student is the estimate of the effect of distillation under this recipe.

Intervals condition on the selected checkpoints and treat rows as independent; they omit seed and selection variation. Dev was used for screening and checkpointing. This is not a fresh independent test. The two previously recorded original train–test duplicate groups were retained. This procedure does not rule out near-duplicates, shared tree ancestry or overlap with upstream training material. No post-test changes or tuning were performed.

## CPU usage and verification

- Teacher timing probe: 256 train rows in 1.773 s (144.4 rows/s); 557.6 s projected for the selected training cache.
- Teacher warmup, probe, train and dev scoring: 356.6 s; teacher stage including input preparation and student timing probe: 369.3 s. Teacher secondary scoring: 16.4 s.
- Student update loops: 1017.2 s across 10 attempts; student stage including dev and freeze: 1040.2 s.
- Secondary evaluation: 19.6 s. Total charged wall compute: **23.82 min** (1429.1 s), excluding dependency/setup downloads and packaging. Peak RSS: 1177.4 MiB. Two CPU threads; 4 GiB cgroup limit.
- See [offline tests](offline-tests.log), [runtime environment](environment.txt), [machine](machine.txt), and [reproduction and teacher provenance](../../docs/kd/PROTOCOL.md).

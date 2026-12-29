# Measured results

Final chat checkpoint: **`pretrained-a-s17`**, selected on validation only. Test results below come from one locked comparison using 1,821 labeled Stanford SST sentence roots.

| Frozen representative | Parameters | Dev accuracy | Dev macro F1 | Test accuracy | Test macro F1 | Test accuracy Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 18,372 | 80.28% | 0.8026 | 81.33% | 0.8132 | 79.47%–83.05% |
| Scratch Transformer (`scratch-a-s17`) | 1,295,874 | 77.41% | 0.7739 | 78.64% | 0.7863 | 76.70%–80.46% |
| Fine-tuned Google BERT (`pretrained-a-s17`) | 4,386,178 | 81.65% | 0.8164 | 81.27% | 0.8125 | 79.42%–83.00% |

Confusion matrices (rows actual; columns predicted; class order negative, positive):

- TF-IDF + logistic regression: `[[725, 187], [153, 756]]`
- Fine-tuned Google BERT: `[[771, 141], [200, 709]]`
- Scratch Transformer: `[[699, 213], [176, 733]]`

Selected model CPU latency: **2.538 ms p50 / 4.884 ms p95** on 2 threads. Batch 1, includes tokenization and model forward, 70 synthetic probe timings after 30 warm-ups, excludes load time.
Total timed fitting and benchmark steps (including the baseline's initial fit): 479.9 s. Median and tail timings are host-specific.

## Development study

![Validation accuracy by epoch](validation-curves.svg)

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

Three-seed validation aggregates for the pilot variant replicated in each family (mean ± sample SD, percentage points):

- `scratch-a`: 76.53% ± 1.07 pp.
- `pretrained-a`: 81.31% ± 0.34 pp.

## Timing benchmark (24 training steps; not eligible)

| Run | Parameters | Examples/sec | Train seconds | Peak process MiB |
|---|---:|---:|---:|---:|
| `bench-pretrained-1` | 4,386,178 | 406.8 | 3.78 | 650.3 |
| `bench-pretrained-2` | 4,386,178 | 634.4 | 2.42 | 655.8 |
| `bench-scratch-1` | 1,295,874 | 684.3 | 2.24 | 513.2 |
| `bench-scratch-2` | 1,295,874 | 1168.8 | 1.31 | 515.0 |

## Duplicate audit and limitations

- dev: 872 rows, 0 within-split exact-normalized duplicate groups.
- test: 1,821 rows, 0 within-split exact-normalized duplicate groups.
- train: 6,920 rows, 9 within-split exact-normalized duplicate groups.
- dev:test: 0 cross-split exact-normalized duplicate groups.
- train:dev: 0 cross-split exact-normalized duplicate groups.
- train:test: 2 cross-split exact-normalized duplicate groups.

No rows were removed for duplication; original membership was preserved. This does not rule out paraphrases or overlap with BERT pretraining. See the data and model cards for interpretation limits.

## Authored behavior probes (not test examples)

| Probe | Text | Label | Uncalibrated score |
|---|---|---|---:|
| direct praise | The soundtrack was lovely and the lead made every quiet moment count. | negative | 0.519 |
| direct criticism | The plot wandered for two hours and gave me no reason to care. | negative | 0.908 |
| negation | I did not expect to like it, but I left smiling. | negative | 0.729 |
| mixed sentiment | The cast was wonderful; the story was a complete mess. | positive | 0.911 |
| sarcasm | Just what I wanted: ninety minutes of people explaining the plot to each other. | negative | 0.942 |
| neutral input | The film starts at seven. | negative | 0.946 |
| domain shift | My bank reversed the duplicate charge in five minutes. | negative | 0.957 |

The selected model labeled the direct-praise probe and the ultimately positive negation probe negative. It also labeled the neutral schedule sentence negative with a high score. Neutral and mixed probes have no defensible binary gold label; high softmax scores are not evidence of reliable confidence. An ID-only held-out error sample is in `metrics.json`.

Machine-readable records: `experiments.json`, `frozen.json`, `metrics.json`, `duplicate-audit.json`, and `status.json`.

## December 29, 2026 UTC: frozen IMDb-to-SST transfer

New full-review distilled Transformer: **74.5195% (1,357/1,821)** on the reused official SST binary test; matched gold-replay control **65.1840% (1,187/1,821)**. On the separate 6,047 SST training-root comparison corpus: **74.4336%** vs **66.7438%**. No retraining or SST checkpoint selection. [Protocol, results, and weight links](../experiments/full_review_sst_transfer_v1/README.md).

## December 29, 2026 UTC: joint SST/IMDb adaptation

**Joint SST/IMDb adaptation:** [Matched SFT vs SFT + DPO](../experiments/joint_sft_dpo_v1/README.md): selected joint_sft_dpo scores **87.88% IMDb**, **78.97% SST**, equal-dataset mean **83.43%**; 85% target not met.

## December 29, 2026 UTC: classical teacher comparison

Frozen classical teacher: **91.9720% IMDb / 79.0225% SST / 85.4973% equal-dataset mean**. Joint Transformer: **87.8840% / 78.9676% / 83.4258%**. The teacher exceeds 85%; the student has not beaten it. [Verified comparison](../experiments/classical_teacher_joint_evaluation_v1/README.md).

## December 29, 2026 UTC: phrase Transformer

**Phrase Transformer:** [Full results](../experiments/phrase_set_transformer_v1/README.md): 91.96% IMDb, 79.90% SST; does not beat both teacher thresholds.

## December 29, 2026 UTC: checkpoint-stability follow-up

Three prespecified neural weight averages failed the stronger validation gate (IMDb at least 2,873/3,078 and SST at least 702/872). The two strong-teacher averages each scored 2,869 IMDb / 701 SST; the six-checkpoint average scored 2,866 / 702. **No official-test evaluation occurred.** This does not change the preceding near-miss result. [Full validation-only record](../experiments/phrase_checkpoint_stability_v1/README.md).

## December 29, 2026 UTC: phrase-dropout robustness follow-up

Two separately frozen 1,200-update continuations used 10% and 25% phrase-ID dropout. Each candidate averaged updates 600/900/1,200. Development counts were respectively **2,867 IMDb / 703 SST** and **2,868 IMDb / 703 SST**; both failed the required IMDb count of 2,873 (SST gate: 702). **No further official-test evaluation occurred.** Both candidates and all six checkpoints are retained. The teacher is training-only and is not part of inference. This adaptive follow-up does not change the preceding official scores or establish an improvement. [Protocol, validation metrics and recount](../experiments/phrase_robustness_v1/README.md).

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

[Full protocol, diagnostics, independent recount and weights](../experiments/common_pattern_experts_v1/README.md).

## December 29, 2026 UTC: experiment concluded by owner acceptance

The owner accepted the standalone phrase Transformer as a satisfactory practical match to the classical teacher and ended this research cycle. Final scores remain **91.960% IMDb / 79.9012% SST**, compared with teacher **91.972% / 79.0225%**. The exact accepted weights are preserved; no new training or official evaluation occurred for closeout. The three stability averages, two dropout arms and five pattern/expert/compression arms remain documented failures of their development gates. This is an accepted stopping point, not proof of a global optimum. [Consolidated final report, complete last-iteration tables and model download](../docs/FINAL_RESULTS.md).

# Joint SST/IMDb adaptation: SFT versus SFT + DPO

Completed December 29, 2026 UTC. **85% equal-dataset mean target not met: 83.4258%.**
Validation selected **joint_sft_dpo, block 4**. This endpoint alone was scored on both reused official test sets; tests did not select the winner.

| Official test | Starting IMDb-distilled model | Selected joint model | Change |
|---|---:|---:|---:|
| IMDB | 88.1440% | **87.8840% (21971/25000)** | -0.2600 pp |
| SST | 74.5195% | **78.9676% (1438/1821)** | +4.4481 pp |
| Equal-dataset mean | 81.3317% | **83.4258%** | +2.0941 pp |

## What changed

Both arms start from the same 2,296,129-parameter IMDb-trained Transformer. They see the same 6,909 SST roots, 60,168 training phrases, 21,694 IMDb gold reviews and 8,192 existing soft-pseudo reviews, with equal loss weight per domain. Each arm has 4,000 updates. No new pretrained weights, generated reviews, Jev, Hyperagent, or other paid inference calls. All input tokens are retained; one shared head serves both datasets without dataset routing.

The plain arm uses supervised/soft-target cross-entropy. The DPO arm adds a 0.25-weighted binary preference objective relative to the frozen parent, beta=0.5, on gold labels only. Preferences are correct-versus-incorrect classes derived from existing labels; this is not human preference data or generative reasoning. It tests whether the optimization objective helps beyond joint data exposure.

## Complete validation trajectory

Blocks are 500 optimizer updates, not complete dataset passes. The unchanged parent was also eligible for selection. Both datasets have equal weight in nomination.

| Arm | Block | SST dev | IMDb dev | Mean | Mean log loss |
|---|---:|---:|---:|---:|---:|
| parent | 0 | 75.3440% | 89.4737% | 82.4089% | 0.419752 |
| joint_sft | 1 | 76.2615% | 89.8635% | 83.0625% | 0.385682 |
| joint_sft | 2 | 79.0138% | 89.1163% | 84.0650% | 0.375443 |
| joint_sft | 3 | 80.2752% | 89.6361% | 84.9557% | 0.382434 |
| joint_sft | 4 | 80.8486% | 89.2788% | 85.0637% | 0.373382 |
| joint_sft | 5 | 80.8486% | 88.7589% | 84.8038% | 0.396119 |
| joint_sft | 6 | 80.3899% | 88.8564% | 84.6232% | 0.405172 |
| joint_sft | 7 | 80.5046% | 89.0188% | 84.7617% | 0.408526 |
| joint_sft | 8 | 80.0459% | 88.9539% | 84.4999% | 0.419989 |
| joint_sft_dpo | 1 | 75.9174% | 89.6686% | 82.7930% | 0.472614 |
| joint_sft_dpo | 2 | 79.0138% | 89.1813% | 84.0975% | 0.472225 |
| joint_sft_dpo | 3 | 79.9312% | 89.3762% | 84.6537% | 0.497980 |
| joint_sft_dpo | 4 | 81.0780% | 89.5387% | 85.3083% | 0.488531 |
| joint_sft_dpo | 5 | 80.9633% | 89.1488% | 85.0561% | 0.525882 |
| joint_sft_dpo | 6 | 80.6193% | 89.1163% | 84.8678% | 0.543585 |
| joint_sft_dpo | 7 | 80.7339% | 89.1488% | 84.9414% | 0.556351 |
| joint_sft_dpo | 8 | 80.6193% | 89.1163% | 84.8678% | 0.575662 |

## Interpretation and limits

Validation log loss is reported alongside accuracy: an objective can improve the number of correct labels while worsening probability quality. No calibration was fitted. Accuracy determined nomination according to the frozen rule; the loss only broke exact accuracy ties.

This is one seed and one fixed hyperparameter setting for each arm, not a universal ranking of SFT, DPO, PPO or GRPO. Only the validation-selected endpoint received final test evaluation, so the arm comparison is on validation. Shared benchmark history makes these exploratory reused-test results. Exact-match exclusions do not rule out paraphrases, teacher exposure or all historical overlap. The 6,047-row SST training-root comparison corpus is no longer a valid evaluation endpoint for this continuation because it overlaps its supervised training data.

The shared architecture makes predictions on sentences and reviews, but two movie-sentiment datasets do not establish broad generalization to unrelated domains. The 85% goal is the arithmetic average of two accuracies, not pooled accuracy and not a claim that each dataset exceeds 85%. No further training was launched after final scoring.

## Verification and artifacts

[Frozen protocol](PROTOCOL.md) · [Configuration](config.json) · [Nomination](results/nomination.json) · [Test results](results/test-results.json) · [Independent recount](results/independent-verification.json)

[Download standalone selected model, vocabulary, inference code and all 16 epoch checkpoints](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-joint-sft-dpo-v1). The selected weights are also included separately inside the archive. Logits and labels for the final tests are included without raw test text. Numeric training arrays and optimizer states remain locally archived.

Verification covers the exact DPO/categorical identity, gradient signs, deterministic nonduplicating pool draws, all 32 saved epoch/domain validation counts, both final test counts, nomination/source/weight hashes, and the selected weight payload inside the ZIP.

## Reproduction

Use the full-review Jetson environment (or compatible CPU environment) and the existing archive layout. The earlier experiment supplies the frozen parent, tokenized IMDb inputs, pinned SST training source, and official test files. A fresh output directory is required. Run on CPU with `--device cpu` if desired; training speed and numerical outcomes can differ.

```bash
python experiments/joint_sft_dpo_v1/test_objective.py
python experiments/joint_sft_dpo_v1/run.py \
  --archive /path/to/archive \
  --out /path/to/new-output \
  --imdb-test /path/to/test-00000-of-00001.parquet --device cuda
python experiments/joint_sft_dpo_v1/report.py --work /path/to/new-output
```

## Frozen classical-teacher comparison

The teacher scores **91.9720% IMDb and 79.0225% SST**, averaging **85.4973%**, versus this student’s **83.4258%**. SST differs by only one correct answer; most of the gap is on IMDb. [Full evaluation and verification](../classical_teacher_joint_evaluation_v1/README.md).

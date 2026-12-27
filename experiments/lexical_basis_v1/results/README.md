# Lexical sharing beat a shuffled control but added only seven correct decisions over ordinary training

**Do not advance this parameterization.** Aligning lexical features with the correct tokens produced 54 more correct decisions than rotating them, but only **7 more than the original student without the sharing mechanism**. The [pre-fit rule](https://github.com/maxxie114/sentiment-transformer-experiment/commit/7d0295e2a009c23de7d463c5e0ed59e3378f09cc) required 47 more than *each*. The rotated control was 47 decisions worse than the ordinary baseline. The control comparison alone therefore overstates what changed relative to an unmodified student.

**Scope:** one previously inspected training fold, 1,175 distinct omitted training sentences and two random starts. This is a study of transfer, not an official SST score or independent release evidence. The teacher was pretrained and fine-tuned on SST-2. Its input embeddings may already reflect supervision on these same training sentences. No teacher sentence pass was made, but this is not teacher-free training. The teacher and auxiliary map were absent from the student forward pass used for scoring.

## Results with both controls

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

The intervals resample the 1,175 roots as paired units with both starts and all methods kept together, 20,000 draws using NumPy default RNG seed 20270107. Each root contributes two decisions per policy, not two independent examples. A separate numerical convolution of the anonymous paired changes gave the same interval endpoints except the primary upper endpoint, which differed by one net decision (+3.830 rather than +3.787 pp). The locked simulation remains the reported statistic. Neither calculation covers selection across studies, other folds, teacher exposure or retraining variation.

## What was trained and what was scored

Each compact Transformer began at exactly the existing random student weights. Its train-time token lookup was `E[i] + Z[i]A`: a trainable token vector plus a shared correction. A began as a zero matrix, so the effective student at step zero was identical across conditions. Z contained the fixed, centered, row-normalized input vocabulary from the pretrained SST-2 DistilBERT teacher. The matched control permuted these same rows among IDs in the same fit-frequency and WordPiece-continuation strata. The permutation moved all 30,418 eligible IDs across 29 strata. Training used ordinary smoothed classification loss, not sentence-level teacher labels or the preceding family weights. Both arms had 1,087,362 trainable parameters during learning. Shared updates allow gradients from one token to affect other tokens. The control matches the feature multiset, not the training geometry or word meanings.

Each final correction was merged into the student token table. Reconstruction checked all 30,522 rows per model against a separate float64 calculation (maximum absolute error <1.85 × 10⁻⁷), including exact preservation of rows 0–103. All four resulting standalone student identities were sealed together **before** query scoring. The scorer rebuilt those exact tables, loaded the original 1,062,786-parameter architecture strictly, and used that model alone. Neither teacher vectors nor the extra trainable matrix are needed by this folded model at prediction time. The offline reconstruction of the folded weights does require the pinned basis. No weights are published.

Fold 0 of the [original training plan](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) was the only matched-block fold identical to the [full token-containment purge](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be). Its 56,863 fit rows contain no non-root of at least four content WordPieces found in a query root. Shorter matches, related reviews and other shared context can remain. Past results were known. We kept both [unweighted prior fits](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0) as cached controls, not repeated model calls. We used the same saved [PR58 input and historical-control bindings](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3e6021c66f8cfbc42974dc6b6cce2710fae225c0).

## Post-hoc coverage check

After the stop decision we [fixed one descriptive split](COVERAGE.md): whether any content ID in the omitted root was absent from all fit inputs. The [reconstruction](coverage_audit.py) used cached decisions only; the original criterion and all models stayed fixed. It considers all content tokens, not only alphabetic spellings.

| Training roots | Distinct roots | Aligned | Rotated | Ordinary | Aligned − ordinary |
|---|---:|---:|---:|---:|---:|
| At least one absent ID | 346 | 535 / 692 | 503 / 692 | 536 / 692 | −1 |
| Every ID seen | 829 | 1,316 / 1,658 | 1,294 / 1,658 | 1,308 / 1,658 | +8 |

The overall gain of seven was not concentrated among the sentences with absent tokens. The largest apparent improvement over rotation in that group mostly reflects how poorly the rotated control did. This split cannot establish why the errors changed or attribute a decision to one token.

## Execution and verification

Four fits, 4,752 optimizer updates, 12 closed time reservations, 8 complete optimizer states (105,533,056 bytes) and 8 paired historical trace prefixes. Charged training time 221.445 seconds, summed segments 220.932 wall seconds / 437.410 CPU seconds, peak RSS 841.02 MiB. Shared preparation, verification, scoring and recovery are separate. No worker restart. A second implementation checked all 7,050 decisions (4,700 new; 2,350 previously cached) and the seeded resampling arithmetic. Maximum float64 log-loss discrepancy <1.12 × 10⁻¹⁶. Four private recovery parts each matched 35 original files after fresh download. The original SST development and historical internal splits, and SST, IMDb and Yelp tests, stayed closed. No nomination or deployment change. The independent ≥90% release condition remains unmet.

[Protocol](protocol.json) · [Training ledger](evidence/execution.json) · [Joint freeze](evidence/freeze.json) · [Report](evidence/report.json) · [Decision audit](evidence/audit.json) · [Coverage](evidence/coverage.json) · [Tests](tests-complete.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_basis_results.py
python -B -m unittest -v test_basis_results
# Optional original records for explicit external checks:
python -B verify_basis_results.py --protocol /path/to/PR61/protocol.json \
  --family /path/to/PR58/protocol.json --previous /path/to/PR55/evidence \
  --sparse /path/to/PR53/aggregate.json
```

The verifier and 27 tests are standard-library only. The first 23-test pass is also retained. Public checks validate commitments, training accounting, summary arithmetic, independent distribution quantiles and the earlier controls. They cannot recover private per-root decisions or run the neural models. The optional private coverage calculation additionally requires PR53 on `PYTHONPATH`, NumPy and authorized caches. Training and evaluation sources are in the [pre-fit archive](https://pub.hyperagent.com/api/published/pbf01MAW0SJ3P_3HHMSXSE18908VZY/sst-lexical-basis-prefit-v1.zip). The protocol and pre-fit checker are unchanged, and the results verifier adapts the structure of the [earlier PR59 arithmetic check](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0c0cac3bf3081a675e21d0b73704a3edc2c4d5d5). Suggested additive path: `experiments/lexical_basis_v1/results/`.

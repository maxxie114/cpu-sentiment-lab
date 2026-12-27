# Parent centering recovered part of the loss, not an improvement

**The positive-direction models averaged 82.91% on reused SST development data, below the unchanged parent's 83.37%.** They recovered 1.491 percentage points relative to the earlier full-interaction continuations, but that was not the primary comparison. Against the parent they lost 0.459 pp, with a descriptive 95% interval of [−1.376, +0.401] pp. They made three and five fewer correct decisions and had higher log loss in both shuffles. **The fixed continuation rule failed. Stop this direction rather than tune the scale.**

No independent held-out score is claimed. The 872 original binary SST development sentences and the 284 artificial clause sets had already been used. No original SST, IMDb or Yelp tests were accessed. No new weights are published or eligible for promotion. The independent nominee seed201 and deployment recommendation v0.5 are unchanged.

## 1. Fixed terminal comparison

Let P be the untouched `old-l2sp-461` parent, T the full-interaction continuation and N the zero-interaction continuation for one shuffle. The positive direction **P + (T − N)/2** and negative sign control **P − (T − N)/2** have the same parameter separation as T and N, but midpoint P. This subtracts each trained pair's common displacement, not a grand average or a projection. Only final step 284 was used. No training, coefficient sweep, layer selection, threshold tuning or optimizer reset. Each endpoint is one standalone three-block Transformer with a random-initialization lineage, a pretrained WordPiece vocabulary and inherited supervision from the pretrained [SST-2 DistilBERT teacher](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13). No teacher is required at inference.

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

The [full report](evidence/report.json) includes all nine endpoint summaries and every paired contrast. The primary estimate is the arithmetic mean across the two shuffles, both descendants of the same fitted parent. The five contrasts use identical draws of normalized sentence groups (872 distinct keys, 20,000 resamples, NumPy RNG 20270104). The intervals condition on these models. They do not represent uncertainty across independent starts, account for repeated development tuning or address possible review dependencies. The earlier results were known before the experiment was designed.

## 2. What survived of the synthetic behavior?

The [original screen](https://pub.hyperagent.com/api/published/pbf01MAVWMRNT_SNDCR6Y3EZ1G43WW/sst-clause-interaction-screen-v1.zip) measures the difference in clause-order responses under “but” versus “although”. The signed interaction I is a model behavior, **not** a human sentiment label. Mean teacher I was +0.50954 on these reused artificial pairs. Lower mean absolute distance to teacher I denotes a closer behavioral match, not higher classification accuracy.

| Model | Mean I | Mean absolute distance to teacher I |
|---|---:|---:|
| Parent | +0.00516 | 0.50438 |
| Positive direction | +0.03635 | 0.47378 |
| Negative direction | −0.00273 | 0.51227 |
| Earlier full | +0.20993 | 0.33121 |
| Earlier null | −0.00635 | 0.51601 |

The positive direction retained some response relative to the parent but much less than T. Preserving the parameter difference did not preserve the same behavioral difference. The two underlying trained paths changed the network nonlinearly. One cannot infer that the common displacement alone caused the loss in accuracy.

**Decision rule:** both positive-direction accuracies better than P — no; positive mean log loss no worse than P — no; positive mean distance to teacher I smaller than P — yes. All three were required. This branch is closed. Any inherited screen flags inside the per-model diagnostic JSON are not selection criteria for this study.

## 3. Provenance and integrity

[Pre-construction lock and source](https://pub.hyperagent.com/api/published/pbf01MAVXS9WX_5M7FDAHRN4NDJT3T/sst-clause-center-prefit-v1.zip) · [Training geometry](https://pub.hyperagent.com/api/published/pbf01MAVXK38T_1F0BH7QBW3TPP9VF/sst-clause-geometry-v1.zip) · [PR50 comparison](https://github.com/maxxie114/sentiment-transformer-experiment/commit/bc0d2778ceac9d2da95cc24db807dfde81bcb704) · [Original full-root parent](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip)

Two float64 reconstruction routes checked all 1,797,122 unfrozen coordinates per model before and after float32 output. The 7,813,632 token-table coordinates remained identical. The largest midpoint residual was 7.46 × 10⁻⁹ or less; the largest difference residual was 1.20 × 10⁻⁷ or less. Each squared displacement matched the prescribed one quarter of the earlier paired squared distance. Construction took 0.81 wall seconds (1.07 CPU seconds), with 517.97 MiB peak process RSS. Scoring recorded 10.75 wall seconds (19.57 process CPU seconds), excluding separate preflight, audit, tests and archival. These are not total historical training costs.

All four endpoints froze together before any new scoring. The [arithmetic audit](evidence/audit.json) verified 7,848 SST decisions: 3,488 new and 4,360 from frozen prior caches. Eight log losses were independently recalculated from saved logits (maximum discrepancy below 6.62 × 10⁻⁸). The parent loss remained bound to the earlier report because its raw logits were not retained. Of 11,360 synthetic two-class responses, 4,544 were new; all 6,816 earlier responses, including the teacher's, were reused without inference. The scalar synthetic cross-check had maximum absolute summary error below 1.12 × 10⁻¹⁶. The four new files and the private supporting evidence were recovered from storage and compared against 49 originals before release. No new optimizer state exists.

| Evidence | SHA-256 |
|---|---|
| [Protocol](evidence/protocol.json) | `c39207a90839885cf1cbf78c9ec7102883e0786b1cbdad9c777ac81d5427b431` |
| [Joint freeze](evidence/freeze.json) | `2fb1892bafd4780dede666645440dd19a5b25a3a487f3723eeccc24ca0a38507` |
| [Report](evidence/report.json) | `98034af59e053bccf17ead714a01de5f3e5a3737c35c98fe421b7c16e23b0a09` |
| [Scoring receipt](evidence/receipt.json) | `7ebb65db9a6b22098fb4c8cfb79d7704e816287b2e7830b42e372d744d6e9460` |
| [Audit](evidence/audit.json) | `5ee28e141b63a38faf7946b5c1735275f825e4ba68a2687d8a49f3e5e95268de` |

## 4. Public verification

```sh
sha256sum -c SHA256SUMS
python -B verify_center_results.py
python -B -m unittest -v test_center_results
```

The verifier and 14 tests require only the Python standard library. Optional arguments: `--protocol PATH` to the exact center pre-fit `protocol.json`, `--prior DIR` to the earlier [PR50 evidence](https://pub.hyperagent.com/api/published/pbf01MAVXC4J7_PY6FTN6R3P8VHFTY/sst-clause-interaction-results-v1.zip) directory, and `--previous-geometry DIR` to the training-geometry directory. The checker reconciles the frozen metadata and anonymous aggregate counts. Its supplementary bootstrap-by-convolution quantiles agree with the primary interval to reported precision. Two secondary interval endpoints differ from Monte Carlo by one net decision (0.0574 pp); the locked seeded intervals stand. Private model inference and the ordered bootstrap sequence cannot be reconstructed from public summaries. An initial post-run checker looked for the parent prediction pin in the marker rather than the protocol; the checker was fixed without modifying the protocol, model files, scoring or evidence. No scoring was repeated.

Install additively under `experiments/clause_interaction_v1/center-results/`. `parent-report.json` and `parent-receipt.json` are byte-identical copies of the previous PR50 report and receipt. No weights, ordered outputs, input text or private references are included.

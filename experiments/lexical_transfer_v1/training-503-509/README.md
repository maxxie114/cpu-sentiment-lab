# Lexical priming | First two training completions

**Training evidence only.** The first two new students completed the locked recipe: **10,164 of 15,246 task updates** and **24 of 36 extra lexical steps**. At this cut the third seed (521) had not started. There is no all-seed freeze, model score or selection here. The [pre-fit record](https://pub.hyperagent.com/api/published/pbf01MAVR7R04_J4355GXJER11KJJW/sst-lexical-prime-prefit-v1.zip) is unchanged. The earlier development outcomes were known. New model evaluation is prohibited until all three have finished and frozen together.

## Did the intervention reach the embeddings?

The 12 SGD steps increased the mean direction cosine across all 30,418 eligible vocabulary IDs from about zero to **0.7236** (503) and **0.7231** (509). Those means include IDs that never occur in the training text. The distinct check below uses the 745,920 clean content **occurrences**, assigning no weight to unseen IDs. Each cell is replay → primed, comparing the same initial student and same downstream schedule. A cosine is not a classification accuracy.

| Seed | Task step 690 | End of expansion: 4,830 | Final: 5,082 |
|---|---:|---:|---:|
| 503 | 0.1542 → 0.7317 | 0.3632 → 0.7331 | 0.3623 → 0.7316 |
| 509 | 0.1761 → 0.7330 | 0.3939 → 0.7312 | 0.3935 → 0.7302 |

The intended difference survived joint and gold-only training in both runs. The student input embeddings began randomly but entered sentence training **after** receiving additional pretrained lexical supervision. The teacher is SST-2-fine-tuned DistilBERT; the students use its WordPiece vocabulary, projected lexical geometry and other training-only targets. No teacher parameter assignment or teacher at inference. More lexical supervision and more computation than the replay arm are deliberate. Neither the direction nor magnitude of an accuracy change is implied.

| Seed | Charged wall / cap (s) | Training segments (s) | Segment CPU (s) | Peak RSS (MiB) | Above norm 1, expanded / roots |
|---|---:|---:|---:|---:|---:|
| [503](evidence/seed-503.json) | 1,078.07 / 1,500 | 1,074.98 | 2,130.97 | 1,621.91 | 3,228 / 8 |
| [509](evidence/seed-509.json) | 1,099.70 / 1,500 | 1,096.76 | 2,173.81 | 1,605.67 | 3,261 / 4 |

Each row covers 4,830 expanded and 252 root updates plus the 12-step pre-phase. Each log's last progress line precedes the separately charged export. All 20 time reservations closed. The operator verified 16 private checkpoint payload hashes and compared every task stochastic trace entry, learning rate, terminal RNG and every final tensor against its intended reference. The primed students differ from the controls. Four private recovery parts were saved and re-downloaded. Shared parent integrity checks, backup transfers and review time are separate overhead. All SST, IMDb and Yelp tests remain sealed. Seed201 and v0.5 retain their earlier roles. No weights are included or approved for release.

## Verify offline

```sh
sha256sum -c SHA256SUMS
python verify_prime_training.py
python -m unittest -v test_prime_training
```

Optional: add `--protocol PATH --diagnostic PATH` to the verifier, pointing to `protocol.json` and `lexical-prime/diagnostic.json` in the downloaded pre-fit bundle. It checks byte identity of the protocol, hashes, ledger carry, all persisted record links, all 50 trace prefixes, arithmetic of the three alignment measurements, and (with the diagnostic) recomputes the replay-side weighted cosines from the preceding audit. It cannot re-evaluate private tensors or independently authenticate the operator's data. The tests use only the standard library. Preserve these records verbatim under `experiments/lexical_transfer_v1/training-503-509/`; do not replace the [diagnostic](https://pub.hyperagent.com/api/published/pbf01MAVR3K2W_6JM8KMZF34HCCATC/sst-lexical-transfer-diagnostic-v1.zip) or pre-fit folder.

# Type-context v1 | First two completed training seeds

**Seeds 503 and 509 have completed 10,164 updates, with 36 durable checkpoints and all 50 planned trace comparisons accounted for.** This is a training record, not an accuracy result. At the snapshot boundary the study still required seed 521, a joint freeze and the single locked development analysis. Neither completed treatment was scored early. This package belongs in a new directory such as `experiments/type_context_v1/training-503-509/`, leaving [the PR40 protocol](https://github.com/maxxie114/sentiment-transformer-experiment/commit/065b027dcb10b0cadfacdf9113975a41918dc514) unchanged.

The treatment changes only the teacher’s intermediate content-token target direction. Three-block students start from random weights using a pretrained WordPiece vocabulary and SST-2 DistilBERT supervision. Model shape, seed-specific initialization, labels, minibatches, dropout streams, optimizer settings, teacher logits, final teacher-layer targets and the final gold-only phase are matched to previously completed clean-replay controls. No trained control tensor initializes the new runs. See the [pre-fit source and method](https://pub.hyperagent.com/api/published/pbf01MAVKWZYE_7HXGXPK2HQ8PJ7TJ/sst-type-context-prefit-v1.zip).

## Recorded costs and integrity

| Seed | Updates | Snapshots / trace checks | Segment wall s | Process CPU s | Ledger s / 1,500 | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| [503](evidence/seed-503.json) | 5,082 | 18 / 25 | 1,099.58 | 2,175.47 | 1,114.81 | 1,655.88 |
| [509](evidence/seed-509.json) | 5,082 | 18 / 25 | 1,063.65 | 2,104.30 | 1,069.90 | 1,648.66 |

Each expansion pass has two saved boundaries but three trace checks. We retain the 230-update and end-of-pass states and verify the intervening 460-update trace as well. After seven passes, four gold-only root passes add four checks and four snapshots. The full trace hashes include minibatch, mask, RNG and lexical-sampling commitments. They do not measure learning quality or imply equality of gradients.

- **503:** [window 1](evidence/context-fit-01.log) ended as planned at 2,760 updates. [Window 2](evidence/context-fit-02.log) resumed from that state and completed at 03:46:12 Pacific on 27 December 2026. The first 596.905560 seconds were carried forward, not refunded. The two setup/restore sections, 18 segment sections and export account for 21 closed receipts.
- **509:** [one window](evidence/context-fit-03.log) completed at 04:05:47 Pacific on the same date. All 20 receipts closed. No time was transferred between seeds. The previously observed environment memory-kill count remained unchanged throughout these windows.
- The cost ledger includes setup, checkpoint restoration, training, writes and export. Shared preflights, verification, testing and archival are overhead; CPU seconds sum work across threads. Peak RSS is a process measure. The last training charge lines are rounded and do not yet include the separate export charge.
- In a separate read-only check of the private terminal states the operator compared all 5,082 per-update stochastic trace entries and learning rates per seed against the paired replay states. All matched. Final student tensors differed from the controls and matched their own exported endpoints. The operator rehashed all 36 private payloads and verified four private backup parts by re-downloading them. No optimizer payload, per-row data, private storage identifier or model weight is included here.

## Public reproduction

Use Python 3.9+ and the standard library from the extracted folder:

```sh
sha256sum -c SHA256SUMS
python verify_context_training.py
python -m unittest -v test_context_training
```

Optionally compare to a separate checkout with `python verify_context_training.py --protocol ../protocol.json` if PR40's `protocol.json` is in the parent directory. The full protocol SHA-256 is `0797810f9223f9051acb62d4b7987ea12702ce7931b751e3ccf11b1cae4497be`.

The checker binds the copied pre-fit lock, reconstructs record hashes, verifies the 18-record chain per seed, compares all 25 recorded trace prefixes to the lock, and reconciles the full-precision opening and closing receipts, carried costs, rounded logs and [completion digests](evidence/completions.json). Twelve regression tests include omission of a trace without a stored checkpoint, clock reset, changed terminal RNG and an edited payload digest. Public metadata cannot independently reconstruct the private tensors or prove the operator’s observations. Hashes are not a trusted timestamp.

The controls will not be retrained or re-scored. The original SST, IMDb and Yelp tests stay sealed. Reused SST dev is exploratory, not an independent release gate. Seed201 and v0.5 remain unchanged. No new model release.

# Seed 503 completion | Six-block SST depth study

**The first of three seeds completed all 5,082 updates.** At 02:04:52 Pacific on 27 December 2026 the fourth execution window exited 0. The last export brought the charged time to **2,394.592706 of 2,400 seconds**. The original two interrupted reservations remain charged in full. This record closes the budget question for seed 503, not the performance question for the study. There is no development score here.

This addendum starts **after** the [PR37 snapshot at step 2,990](https://github.com/maxxie114/sentiment-transformer-experiment/pull/37). It includes only the 12 additional checkpoint records, 14 new opening/closing pairs, the control-trace suffix, fourth-window log, completion record and verification material. It does not replace PR37 or the [PR36 execution lock](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0f57a097312345c3d955652bff3807764933c832). Suggested sibling directory: `experiments/depth_six_v1/completion-503/`.

## Accounting

| Item | Seconds |
|---|---:|
| Carry at update 2,990, including 360 seconds for two unclosed reservations | 1,573.608989 |
| Restore and setup | 4.912448 |
| Twelve training/checkpoint sections | 815.951664 |
| Final export | 0.119604 |
| **Total charged** | **2,394.592706** |
| **Remaining** | **5.407294** |

The last log entry for training shows 2,394.47 seconds before the final export. The opening/closing receipts, not that rounded line, are authoritative. The ledger charges setup, restore, optimization, checkpoint writes and export. Shared prerequisite scans, verification, synthetic diagnostics and archival are separate overhead. These are not billed charges or a claim about total elapsed time.

The last window restored the durable step-2,990 state in the same two-thread CPU environment with the process-local allocator already documented in PR37. It did not replay earlier training, reduce batch size, adjust gradients, replace a seed, reset the budget or amend the protocol. The trainer's cumulative peak RSS in this window was 2,120.73 MiB. The observed memory-kill counter stayed at two. The process and memory observations are operator reports, not implied by the time receipts.

## Reproduce verification

Use Python 3.9+ and the standard library, from this directory:

```sh
sha256sum -c SHA256SUMS
python verify_seed503.py
python -m unittest -v test_verify_seed503
```

For the **complete 25-record verification**, give the checker the original PR37 recovery directory (the one containing `evidence/`):

```sh
python verify_seed503.py --prior ../recovery-503-step2990
```

The default check anchors the new chain to PR37's last record and carried cost and reconciles all new reservations, step traces, log entries and the export record. The `--prior` mode verifies the exact PR36 protocol and PR37 ledger and history hashes, independently reconstructs all prior time charges including the two full interruptions, and checks the combined record chain and all 25 stochastic trace prefixes against the locked three-block replay control. A repeated trace is a check on stochastic pairing, **not** a claim that the architectures learn identical representations.

[Terminal record](evidence/done.json) SHA-256: `e62d0eea8e04cc3da41f233f581e4ff5e5482807fd60d22ee4b4d82b55aee4b6`. The private operator separately checked all 25 optimizer payloads and the endpoint and round-tripped both private recovery parts. Public metadata does not permit reconstruction of the tensors or independently establish their content or the execution date. No model, optimizer payload, raw token, per-row prediction or private storage ID is distributed.

All three depth seeds must finish and freeze together before the planned one-time development analysis. Earlier control predictions remain fixed. Reused SST development data cannot support an independent release claim; no original SST, IMDb or Yelp test set was accessed. The independent-evaluation nominee and deployment recommendation remain unchanged.

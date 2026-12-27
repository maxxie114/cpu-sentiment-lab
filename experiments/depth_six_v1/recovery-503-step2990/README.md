# Six-block SST study | Seed 503 recovery through update 2,990

**Partial execution record, not an accuracy result.** Two attempts ran out of memory. A third window restored the first durable checkpoint and completed all 12 requested segments. At this snapshot, **13 checkpoints were verified, 0 of 3 seeds were complete, all original time charges stood, and no depth evaluation had begun**. Exit 0 describes the bounded third window, not the full study. Neither a partial seed nor a budget-limited run qualifies for evaluation under this protocol.

This is a separate addendum to [the pre-fit execution package](https://pub.hyperagent.com/api/published/pbf01MAVCQ144_WKQ5SB3AXY4FPCSP/sst-depth-six-prefit-v1.zip), integrated by the owner as [PR36](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0f57a097312345c3d955652bff3807764933c832). Place it in a **new** directory such as `experiments/depth_six_v1/recovery-503-step2990/`, leaving the original source, protocol and evidence unchanged. No weights, optimizer data, raw targets, per-row predictions, or private storage references are included. The evidence ends at the third window; later continuations belong to separate records.

## What happened

Times are Pacific, December 27, 2026 (UTC−08). The memory limit covers the entire 4 GiB environment, not just the trainer. The resource limit, two CPU threads, batch sizes, data, model code, optimization settings and time budget did not change.

| Window | Start | Preserved result | Cumulative seconds charged |
|---|---|---|---:|
| [01](evidence/depth-01.log) | 01:18:59 | Step 230 committed. Worker killed, exit 137. Reservation 0002 left open. | 263.673 |
| [02](evidence/depth-02.log) | 01:24:13 | Restored step 230 with glibc allocation adjustments; killed before step 460. Reservation 0004 left open. | 446.838 |
| [03](evidence/depth-03.log) | 01:28:23 | Restored 230 with the installed jemalloc allocator. Committed 460 through 2,990. Planned boundary at 01:47:48, exit 0. | 1,573.609 |

The observed kernel OOM-kill counter rose from zero to one and then two. It stayed at two through window 03. The second shell log has no completion line; the SIGKILL and counter readings in [observation.json](evidence/observation.json) are operator observations, not facts inferable solely from that truncated log. The measured trainer RSS peak through step 230 was 2,250.10 MiB; the recovered process recorded at most 2,135.38 MiB through step 2,990. These are **process** peaks, not total memory or a controlled proof of the cause of either interruption. Nothing outside the training process was stopped to free memory.

### Time ledger and risk of noncompletion

The ledger contains **18 openings and 16 corresponding closing receipts**. The two missing closing receipts cost their full 180 seconds each. The closed charges total 1,213.608989 seconds; there is **no refund for lost work**. The original cap is 2,400 seconds for this seed. Only **826.391011 seconds** remain for 2,092 updates, setup, checkpoint writes and export. That requires less than 0.395025 seconds per update before accounting for overhead. Window 03's 2,760 updates recorded 1,123.30 segment seconds, about 0.4070 seconds per update. At that pace, the remaining updates alone would take about 851 seconds. This is a risk estimate, **not** an observed budget failure. Shared verification, diagnosis, synthetic timing and archival are overhead outside the arm ledger; the ledger is not a measure of total elapsed time or cost.

No budget was enlarged, interrupted timer removed, seed replaced, epoch shortened or checkpoint selected by performance. Keep an incomplete outcome if the original time cap cannot be met. No original SST, IMDb or Yelp test data were opened. Seed201 remains the nominee and v0.5 the deployment recommendation. The three replay controls were not rerun.

## Reproduce the public verification

Use Python 3.9+ standard library only, from this directory. No model, data, third-party API, allocator change or training process is required.

```sh
sha256sum -c SHA256SUMS
python verify_recovery.py
python -m unittest -v test_verify_recovery
```

To cross-check your repository's pre-fit lock, calculate `sha256sum evidence/protocol.json` here and compare it with **the unchanged PR36 protocol**. Both must be `867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599`. The pre-fit ZIP hash is `5fb387e097f0b8846566bebcc5051edc0caa9f085b6449732924f2953e776e41`.

The [verifier](verify_recovery.py) reconstructs the normalized bytes of each [checkpoint record](evidence/history.json) and each individual opening/closing file from [clock.json](evidence/clock.json). The originals used sorted keys, two-space indentation and a trailing newline. It compares the name/seed/plan binding, all 13 replay trace prefixes, the record hash chain, and the independently recorded tip `2304a5430c8c50b1652e3edafe5643f7c6e80f67ec42ff639c88570ea4509492`. It reconciles the log charges with the ledger, including both missing closures. Eight tests include altered state digests, a fabricated refund, missing reservation, late close, wrong paired trace and false completion.

**What this cannot establish:** a published hash is not a trusted timestamp, an independent memory trace or a substitute for the model payload. The private operator separately hashed all 13 corresponding `state.pt` payloads, verified each against its record, and verified the saved archive by downloading and comparing its SHA-256. The public verifier cannot replay private training. It does not claim to.

## Operator-only reproducibility notes

The [`operator/`](operator/) folder contains the actual wrappers and synthetic diagnostic sources, not a turnkey training distribution. Use only in a dedicated working directory with the original PR36 pre-fit files, unmodified PR27 `src/`, the released `fresh` and `analysis-v1` source directories, and the authorized private study materials at the relative paths in `depth-env.sh`. Keep the historical run environment: `runenv.sh` supplies `$PY`, the absolute PR27 and fresh module paths, CPU-only PyTorch, offline model/data flags, Python hash seed 0 and two threads each for OMP, MKL, OpenBLAS and NumExpr. Use the versions recorded in [the lock](evidence/protocol.json). Run `python depth_status.py --all` from the operator workspace, not a public checkout, to verify private payloads. Neither the public ZIP nor a log alone can restore the optimizer.

The synthetic diagnostics use artificial inputs, labels and targets. Only lengths and paired indices are used to construct the stress-test workload. The first six synthetic updates matched the reference digest over student, head, optimizer moments, diagnostic and RNG values under each tested allocator configuration. This is **not** a claim that all future floating-point tensors are invariant across allocators. The matched training trace checks batch plans, masks and stochastic draws, not identical activations across depths. All diagnostic runs, including ineffective glibc tuning, are retained. A short synthetic screen passed before the second OOM: a passing synthetic check does not guarantee headroom for full training.

- `depth_mem_probe.py match` gives the original six-step fingerprint. The `stress` mode adds varying large widths. The early glibc trials used arena/trim/mmap values (2, 262144, 524288) and (1, 67108864, 33554432). `depth_memory_profile.py widths` used the 48 measured width quantiles plus warmup/stress batches. The failed glibc recovery used [the profile settings](operator/depth-memory-env.sh).
- The first jemalloc trial used one arena, 250 ms dirty decay, 0 ms muzzy decay and no background thread. The retained policy also disabled the dedicated oversize arena and used 5,000 ms dirty and 15,000 ms muzzy decay. [The stress trial](evidence/depth-mem-stress.log) included two 64-token batches and then 230 artificial batches with the upcoming actual widths. Peak process RSS was 1,664.18 MiB. These are diagnostic settings on a particular machine, not portable tuning recommendations.
- For the successful window, the operator used the system-installed allocator only for the training command and its children. The library's SHA-256 is in the observation file; it is not distributed. Do not change system-wide settings. Commands below require an authorized, original local workspace, the existing trusted system library at the indicated path, and an idle, exclusively owned run. The synthetic command does not modify the ledger.

```sh
# Operator-only synthetic verification; launch in a subshell.
( source depth-env.sh; source depth-allocator.sh; "$PY" depth_stress.py )
```

The recorded window-03 invocation was `source depth-allocator.sh; bash depth-window.sh 503 12` in a dedicated shell, with output captured in a new log. **Do not execute that as a reproduction test against a live or advanced study.** It would request up to 12 more segments from the current durable state. Future continuation must verify the actual latest chain, ledger, exclusive locks, free memory, disk and absence of a freeze. Preserve all opening and closing files. A subsequent window should never replace this snapshot or start a second writer. All three final endpoints and a new freeze are prerequisites to one development evaluation; an interrupted run grants no exception.

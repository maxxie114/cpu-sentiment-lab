# Type-context transfer | Pre-fit source, diagnostic and execution lock

**Status: training-only signal check and pre-fit protocol. No new student has been scored.** The six-block comparison failed to improve the clean replay control. This next, separate study changes only the teacher's intermediate content-token supervision in otherwise identical three-block runs. Read [DESIGN.md](type-context/DESIGN.md) for the question, correction, controls and limitations.

A simple WordPiece lookup estimated from other training folds reached a mean cosine of 0.814 to the projected layer-3 content vectors, versus 0.441 for a single content-wide mean. This measures the predictability of a target direction, **not classification accuracy**. A second implementation reconstructed the proposed correction for 745,920 content occurrences without loading teacher class scores or human labels. The treatment has no accuracy result at this stage. The source and protocol are additive; place them in a new experiment directory such as `experiments/type_context_v1/`. Do not overwrite `src/`, earlier evidence or prior locks.

## Reproduction without private data

```sh
sha256sum -c SHA256SUMS
python verify_context_lock.py
```

The public checker uses the standard library only. It recomputes the synthetic timing projection, checks all locked source and diagnostic files and verifies the timetable, independent hash agreement and pre-fit estimand. If the earlier public nine-arm report is available, cross-check its exact bytes by adding `--parent-evidence /path/to/extracted-nine-arm-results/evidence` to `verify_context_lock.py`.

For the 28 offline synthetic tests, put the **absolute** PR27 `src`, fresh `study` and PR30 `analysis-v1` directories on `PYTHONPATH` and use the pinned CPU dependencies in [protocol.json](protocol.json). No prior model, dataset, environment credential or network access is required for the tests.

```sh
python -m pytest -q -p no:cacheprovider type-context
```

Tests cover the target formula and specials, unchanged upper-layer and logit targets, exact zero-shift sham equality through optimization, replay trace pairing, low-frequency shrinkage, a simple independent pooling baseline, multiple interrupted restores, checking a trace boundary even when not saved, a full three-arm mock freeze, no second scoring and arithmetic audit. An early synthetic fixture exposed a fixed 64-column indexing assumption; the iterator now reads the supplied matrix width while production still requires exactly 64 columns. The complete real training-only diagnostic was reproduced byte-for-byte after the change. This is software verification, not validation of a performance gain.

| Source or comparison | Verified pre-existing pin |
|---|---|
| [PR27 base](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7) | `8300039993b851443c2954937e7c1fd6b98653f7` |
| [Original fresh pre-fit ZIP](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) | `d749bf33f32dbbeb61be87774f811953ef8a0c7f5ab28b0607df10ee4c8d8b75` |
| [Evaluator ZIP](https://pub.hyperagent.com/api/published/pbf01MAV4J5PG_QEEJF442CDB3ZBH6/sst-fresh-evaluator-source-tests-v1.zip) | `0133e8b21ad45697fb6c5f82bcedc1d13abbd523df1c49a2187d552cec8855ff` |
| [Nine-arm result ZIP](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) | `0bdaaf91791ea4532ecb2b92abc62f144eb9b856390715bb785bd873a67cf95b` |
| [Depth pre-fit ZIP, shape metadata only](https://pub.hyperagent.com/api/published/pbf01MAVCQ144_WKQ5SB3AXY4FPCSP/sst-depth-six-prefit-v1.zip) | `5fb387e097f0b8846566bebcc5051edc0caa9f085b6449732924f2953e776e41` |

## Authorized operator workflow

For private reproducibility, `feature_diagnostic.py --cache INPUT --out FRESH` and `check_table.py --cache INPUT --out FRESH` use only the original pinned cache. `context_probe.py` also needs the original configuration and the depth pre-fit `probe.json` for the synthetic width quantiles. Timing is machine-specific. Neither raw data nor a numerical correction table is included here.

`context_study.py protocol` requires the previously frozen and audited parent, original pre-fit archive, config and cache. It does not train. Real fitting additionally requires the exact protocol hash and verified downloaded execution ZIP and digest. Use `fit --seed S --segments K` for only the next incomplete seed. Recheck the memory and space margin before each invocation. Use `freeze` only after all three finishes. `context_eval.py score` and `audit` additionally require the newly recorded freeze digest, the same train/dev-only directory, pinned tokenizer, and canonical scoring directory. The audit requires the scoring receipt digest. The scripts' `--help` lists exact arguments. Scoring refuses to overwrite saved evidence. Never re-score prior controls. No test data, private identifiers, input text, vectors, recovery states, model weights or per-row outputs are included.

The design and timing were chosen after prior development results were known. A hash binds the files; it does not independently establish chronology or convert repeated development into blind validation.

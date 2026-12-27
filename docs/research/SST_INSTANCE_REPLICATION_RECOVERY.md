# Frozen replication: recovery and reproducibility

All four new arms are complete. Do not rerun them or erase a freeze/dev marker. The source archive is an **additive overlay** to PR #19 merge `aa815c07f3b5053ba3278527ecf9080bb2fc43f4`; the separate model archive preserves all four frozen inference bundles plus all four terminal optimizer/RNG checkpoints. Verify archive SHA256 values and each bundle against the freeze before use. Load trusted optimizer checkpoints only using `torch.load(..., weights_only=True)`.

Prior seed201 bundle, old control run, environment and pinned train/dev-only files are required. Restore them from the independently verified [consistency release manifest](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt) and its recovery guide. Place prior artifacts under `/agent/workspace/recovery/{candidate,rdrop-run,data,env}`; add the PR19 source plus this overlay to `replicate-study`, and the new evidence/checkpoints to `replicate-run`. The old release supplies anchor cache `9996906496b6cb7c9b488b659f6dd3f5cdb16242f9a1b7d7ebe0bb5c55466b98`; never recompute or replace it silently. New freeze SHA256 is `eb323e0c7b5b259069477f68dc9d5f71203f0b01ccbcacd4c7757145bd234b51`. No official test files should exist in the data directory.

Only for forensic recovery of an interrupted copy after checking process ownership, locks, all `done.json`, `freeze.json` and `dev-opened.json`, the original command pattern is:

```sh
cd /agent/workspace/recovery/replicate-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.instance_replication STAGE --data ../data --base ../candidate --out ../replicate-run --prior configs/repr-prespecified.json --control ../rdrop-run
```

Choose `STAGE` as `fit`, `freeze`, or `dev` in order **only after state inspection**. A nonblocking exclusive writer prevents concurrent stages. Fit refuses frozen or dev-opened output and verifies every completed arm before skipping; atomic 16-batch checkpoints bind arm, seed, source lock, batch plan, model, optimizer and RNG trace. Pending bundle writes are quarantined; a final bundle without a done marker is checked against the exact final checkpoint before completing internal evaluation. Freeze requires all four arms and matching paired RNG traces. Dev verifies frozen/current record equality, binds predictions to model/dev identity, and atomically commits each cache directory. Incomplete prediction writes are preserved/quarantined or promoted after validation. Never use interrupted or changed data as a reason to ignore hashes or reopen tests.

Run `../env/bin/python -m pytest -q` with the same offline environment when no training is active. `replication_geometry.py` performs a post-hoc reused train-internal diagnostic on already-frozen models; it is not new validation. See `SST_INSTANCE_REPLICATION.md` and `SST_INSTANCE_REPLICATION_RESULTS.md` for adaptive-design and inherited-pretraining limitations.

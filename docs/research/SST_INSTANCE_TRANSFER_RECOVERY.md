# Completed alternate-student transfer study: recovery

All four arms are terminal. Do not rerun them or change freeze/dev markers. The source/report archive is an additive overlay against merged PR #20 `95f2f57f8b29b8be302999b1422df8433d944ac0`, not a full PR20 checkout. Verify all archive SHA256 values and bundle hashes before use. Separate archives preserve all four model bundles, four terminal optimizer/RNG checkpoints and twelve earlier checkpoints. PyTorch checkpoints are trusted project files only; load them with `torch.load(..., weights_only=True)`.

Recover the previously verified consistency/seed201 files from [the prior manifest](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt), the previously completed replication from its [manifest](https://pub.hyperagent.com/api/published/pbf01MATJQV2Z_8P3SM0ED4K4YFQFM/SHA256SUMS.txt), and pinned train/dev-only inputs and environment using those recovery guides. Do not fetch official test files. The cross-lineage source archive contains `pretext-base/source-archive.zip`; verify its pinned SHA256 `b48cc71f4e67286e7aebf7a3f9252f7428686b5e2ca41918848cc7ce68f8517c`, then extract only `model.json`, `model.safetensors`, and `vocab.txt` from its `sst-transformer-pretext-dev-model/` folder into `pretext-base`. The anchor cache and binding are already included and pinned; do not replace or recompute silently.

Exact layout under `/agent/workspace/recovery`: PR20 source + this overlay in `transfer-study`; restored previous `candidate`, `rdrop-run`, `replicate-run`, `data`, `env`; extracted `pretext-base` and new `transfer-run`. Seed201's full candidate `model.json`, weights, vocab and freeze are checked before data loading. `--data` must be the exact training directory, contain exactly four pinned SST train/dev files and the pinned train-only parquet, and contain no symlinks or extra files. The fixed original test files must not be downloaded or opened.

Only for forensic recovery of an interrupted copy, first check process ownership, exclusive writer, source/data hashes, each arm's complete marker and `checkpoints/step-*/{state.pt,checkpoint.json}`, freeze and dev marker. Never run two workers or rerun completed arms. Original stage command:

```sh
cd /agent/workspace/recovery/transfer-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.instance_transfer STAGE --data ../data --base ../pretext-base --out ../transfer-run --prior configs/repr-prespecified.json --control ../rdrop-run
```

Select `STAGE` as `fit`, `freeze`, or `dev` after inspection. Fit resumes the latest valid atomic checkpoint and refuses frozen/dev-opened output; its external metadata SHA256 and arm/seed/lock/plan binding are verified before loading. Freeze requires all four arms and exactly matching paired RNG traces. Dev validates each model against its frozen record and atomically commits bound prediction directories. Pending partial files are preserved/quarantined or safely promoted after verification; never erase markers to force scoring.

For post-hoc reused-internal geometry, `transfer_geometry.py` accepts the same paths, but its metrics are not independent validation. `../env/bin/python -m pytest -q` runs the offline tests when no training is active. The 192-wide base has unlabeled IMDb train-text pretraining and inherited pretrained DistilBERT SST supervision; these must be disclosed and cannot be relabeled as pretraining-free.

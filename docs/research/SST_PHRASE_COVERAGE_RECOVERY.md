# Coverage study recovery and evidence boundary

The original four 1,205-phrase arms, frozen endpoints and reused-dev scoring are complete. Do not restart or alter them, and never bypass the freeze/dev markers. This delivery is an additive overlay on merged PR #24 `e5f26b0c51f32d56197a3a3c146a69f2bd563463` (also compatible with PR23), not a complete repository replacement. Verify release SHA256s, checkpoint metadata and the freeze before use.

Restore prior seed201, pinned train/dev-only data, two train-tree mirrors, root anchor, trained teacher assets, and the earlier frozen phrase-target study using the earlier release manifests: [consistency](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt), [composition](https://pub.hyperagent.com/api/published/pbf01MATND6DN_75FN7EQN30N2HBDB/SHA256SUMS.txt), [phrase targets](https://pub.hyperagent.com/api/published/pbf01MATP87A4_006KRGXD3WVYYX8Z/SHA256SUMS.txt). Check all exact source/data/model hashes in `composition_data.py`, `phrase_target_train.py`, `phrase_coverage_cache.py` and `coverage-run/lock.json`. These archives omit original SST/IMDb/Yelp test inputs and answers. Never download them for tuning or overlap inspection.

Expected `/agent/workspace/recovery` layout: `coverage-study` (PR24 plus additive source), `coverage-run` (new metadata/caches/bundles/checkpoints), `data`, `candidate`, `tree-data`, `teacher`, `phrase-run-v2` (prior frozen anchor and logits), and `env`. The private `coverage-run/cohorts.json` contains train phrase text and is **not redistributed**; its SHA256 is bound by `cohorts-lock.json`. Rebuild to a *new* path, with pinned train inputs and SciPy 1.13.1 available:

```sh
cd /agent/workspace/recovery/coverage-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python scripts/rebuild_coverage_cohorts.py --output ../coverage-rebuilt/cohorts.json --evidence ../coverage-run
```

The rebuild must say the prior digest matches; copy the verified file to `coverage-run/cohorts.json` only if the expected file is absent and never overwrite a pre-existing one. The teacher cache is included, but pretrained teacher weights and raw tree sources are not. The rebuild was actually tested in the original environment. This is a post-run reconstruction, not proof of an external precommit.

For an **interrupted copy only**, first inspect live process/writer lock, each arm `done.json`, every digest-bound checkpoint, freeze and dev markers. Never run two workers or repeat a completed arm. Original stage command (in the environment above):

```sh
../env/bin/python -m cpu_sentiment.phrase_coverage_train STAGE --data ../data --base ../candidate --tree-a ../tree-data/tree-a.txt --tree-b ../tree-data/tree-b.txt --out ../coverage-run --prior configs/repr-prespecified.json --teacher ../teacher --config configs/research-phrase-target-v1.json
```

`STAGE` is `fit`, `freeze`, or `dev`. Fit refuses existing freeze/dev markers, validates and skips finished arms, and can resume an identity-bound optimizer/RNG checkpoint. Freeze verifies all four endpoints and paired RNG traces; dev refuses to run before freeze and rechecks records and bundle hashes. Do not deserialize untrusted optimizer states. For full offline tests use `../env/bin/python -m pytest -q` in the same environment. Original tests and the fixed seed201 independent-evaluation nominee remain sealed/unchanged; the reused SST dev and historical internal set are exploratory. See the audit addendum for the local precommit limitation and the 51 exact broad-phrase overlaps within old-source trees.

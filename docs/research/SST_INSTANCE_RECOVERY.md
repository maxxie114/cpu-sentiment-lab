# Completed instance-contrastive study: recovery

Both instance arms, their freeze, dev results and representation analysis are terminal. **Do not rerun completed arms or earlier controls.** The source/report archive is an additive overlay to PR #18 merge `a4bcb5a6f2f6bb12ba5a2fe3dd4545e69bb672b5`, not an older whole-tree replacement. The model archive contains both frozen model bundles and both final `resume.pt` optimizer/RNG states; only load trusted optimizer snapshots with `torch.load(..., weights_only=True)`. Verify both archives against the release SHA256 manifest and per-bundle contents against the freeze and `done.json` records.

This study depends on the previously preserved `rdrop-run` controls and `supcon-run` models plus their existing dev prediction records, and on the fixed `candidate` seed-201 bundle. It verifies the old self-anchor freeze `703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f`, SupCon freeze `faf07fdeec1eab64d94bdd0b3d8c0dd015af5e2dff94bae91a89a56424166fe6`, and fixed candidate weights `48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a`. New instance freeze is `6c7824ce9592ee1cfcd1f241b5f1f4ca719ea9bbe9fafbd294fea7d0f01f0d16`. The earlier releases stay intact: [consistency manifest](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt), [SupCon manifest](https://pub.hyperagent.com/api/published/pbf01MATHAN2F_3NHEDDF0SAPQFRQ6/SHA256SUMS.txt).

Historical exact layout is `/agent/workspace/recovery/instance-study` (PR #18 source plus additive overlay), `candidate`, `rdrop-run`, `supcon-run`, `data`, `env`, and `instance-run-v2`. Recreate pinned environment and train/dev-only data following earlier source delivery; never fetch official tests. The audit-only `instance-run` is superseded, has an inaccurate explanatory note, and is preserved separately with its exact original source as `historical/instance-run-audit-v1`. **No training occurred there.** It is evidence only and must not be used as a new run.

For forensic recovery of an interrupted copy only, first inspect all actual processes, source/data/control locks, per-arm `done.json`, freeze and dev markers. Never run two workers against one output. Never invoke fit when the frozen release already exists. Original command pattern:

```sh
cd /agent/workspace/recovery/instance-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.instance_root STAGE --data ../data --base ../candidate --out ../instance-run-v2 --prior configs/repr-prespecified.json
```

`STAGE` is one of `audit`, `fit`, `freeze`, `dev`, chosen only after checking state. Fit resumes atomic optimizer/RNG snapshots every 16 batches and skips checked completed arms. Freeze requires both completed arms; dev checks every frozen model and prior prediction cache. Do not erase markers to force scoring. Post-hoc `instance_geometry.py` uses the same path arguments, historical internal roots, and exact frozen model hashes; it is not independent validation. Full offline regression is `../env/bin/python -m pytest -q` with the environment above.

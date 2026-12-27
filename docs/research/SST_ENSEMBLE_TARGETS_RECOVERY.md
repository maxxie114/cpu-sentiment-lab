# Frozen mixture-target study: recovery

Both new arms, freeze and reused-dev report are terminal. Do not rerun completed arms, old teacher controls or erase frozen/dev markers. This release is an **additive overlay** to merged PR #23 `fb4e39632403f4f483fc4188856e30cc11e71e50`, not a full checkout to overwrite an existing repository. Verify all release archive SHA256s, the model bundles and individual checkpoint metadata before use. Only load trusted optimizer/RNG `state.pt` files with `torch.load(..., weights_only=True)`.

Restore prior seed201, root anchor, pinned train/dev-only data and environment from the [consistency release](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt); restore the completed phrase controls and their prediction caches from the [phrase-target release](https://pub.hyperagent.com/api/published/pbf01MATP87A4_006KRGXD3WVYYX8Z/SHA256SUMS.txt); restore composition v2 source/audit and its two train-tree mirrors from the [composition release](https://pub.hyperagent.com/api/published/pbf01MATND6DN_75FN7EQN30N2HBDB/SHA256SUMS.txt). Never download an original SST, IMDb or Yelp test split. The existing public pretrained SST-2 DistilBERT assets are pinned/verified by the earlier phrase guide; no account or paid API is required.

Two further fixed source archives are required and are **not** redistributed here:
- v0.5 deployment student: https://pub.hyperagent.com/api/published/pbf01MAT6RK76_0B0PNRZNE0S4BXYN/cpu-sentiment-repr-continuation-v0.5.0.zip — archive SHA256 `3ea23c5dfc96b4c095d0496c29d31195c6cec56430efaa361db29644e36a0e0c`.
- 192-wide SST-trained pretext student: https://pub.hyperagent.com/api/published/pbf01MATCFM0K_FSQG8H9NTHDAAKFW/sst-transformer-pretext-dev-model.zip — archive SHA256 `b48cc71f4e67286e7aebf7a3f9252f7428686b5e2ca41918848cc7ce68f8517c`.

Place these as `incumbent-base/source-archive.zip` and `pretext-base/source-archive.zip`, and extract their `model.json`, `model.safetensors`, `vocab.txt` (plus incumbent `freeze.json`) into the corresponding base directory. Verify every file against `BASE_HASHES` in `ensemble_phrase_cache.py`. The new source/report archive includes the small fixed `ensemble.safetensors` cache and `ensemble.json`; their hashes `40549ad4360ec1baa62e2295abd3c65e9aec6f1363b84eefa40b6dfea41c466d` and `f69f23f90b0528d9f4b330dbacda21ef35acb6bc3206c0491d019ef6a301e30f` are locked. Do not recompute or replace them silently.

Exact layout under `/agent/workspace/recovery`: PR23 + overlay in `ensemble-study`; previous `data`, `candidate`, `tree-data`, `rdrop-run`, `teacher`, `phrase-run-v2`, `env`; the two source base directories above; and the new release evidence/model/checkpoint archives in `ensemble-run`. Prior teacher freeze must hash `623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a` and new freeze `979dfad5b8c6e292e9700837f183e1dcde78844bb7bc625e61908e524424318e`.

For forensic recovery of an **interrupted copy only**, first inspect live process/lock, all arm `done.json` and digest-bound `checkpoints/step-*/{state.pt,checkpoint.json}`, freeze and dev marker. Never run two workers or repeat a completed arm. Original stage command:

```sh
cd /agent/workspace/recovery/ensemble-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.ensemble_phrase_train STAGE --data ../data --base ../candidate --tree-a ../tree-data/tree-a.txt --tree-b ../tree-data/tree-b.txt --out ../ensemble-run --prior configs/repr-prespecified.json --control ../rdrop-run --teacher ../teacher --config configs/research-phrase-target-v1.json --incumbent ../incumbent-base --pretext ../pretext-base
```

Choose `STAGE` as fit, freeze or dev only after checking state. Fit refuses freeze/dev, skips verified complete arms and resumes digest-bound optimizer/RNG checkpoints. Freeze requires both new endpoints, matching RNG traces against the existing teacher controls and their intact frozen records. Dev binds current records to freeze and uses prior cached control predictions; never erase markers or bypass hashes. Full offline tests: `../env/bin/python -m pytest -q` with the environment above, when training is inactive.

This is an adaptive repeatedly reused-dev study, not an independent test. The mixture is solely a training target; seed201 remains fixed for its pre-existing independent evaluation, and pretrained-teacher/WordPiece and unlabeled pretext lineage must remain disclosed.

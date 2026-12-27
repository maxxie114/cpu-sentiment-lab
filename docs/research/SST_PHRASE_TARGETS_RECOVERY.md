# Completed phrase-target study: exact recovery

All four arms, freeze, reused-dev report and training-only probe are terminal. **Do not rerun completed arms or erase freeze/dev markers.** This source is an additive overlay to merged PR #22 `258e6c557e92dc7ed765a2070482914de6c11ee3`, not a whole-tree replacement. The separate archives preserve all four frozen inference bundles, four final optimizer/RNG states, and eight earlier optimizer states. Verify SHA256 manifests and bundle/checkpoint hashes before use. Only load trusted project `state.pt` files with `torch.load(..., weights_only=True)`.

Restore the original seed201 candidate, train/dev-only data, root anchor, prior `rdrop-run` and environment using the earlier [consistency manifest](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt). Restore the prior composition **source, v2 audit and frozen records** from its [manifest](https://pub.hyperagent.com/api/published/pbf01MATND6DN_75FN7EQN30N2HBDB/SHA256SUMS.txt). It includes the train-tree recovery guide; recover only its two pinned public train-tree mirrors, never any original test split. Place PR22 plus this overlay at `/agent/workspace/recovery/phrase-study`, prior `candidate`, `data`, `tree-data`, `rdrop-run`, `composition-run-v2`, `env` in their documented paths, and this release's evidence/model/checkpoint archives into `phrase-run-v2`. The `historical/phrase-audit-v1` content is preserved audit-only evidence, not the v2 selection.

This release includes a small pinned teacher-on-train-phrases cache `teacher.safetensors`, SHA256 `7e7c37c68f71b5b7bbc3f977f169ae583647b835048b79ad072dfbf76e3ce0bf`, and its binding `teacher.json`, SHA256 `30c111e448075121fe698ff83059463063e22a2c2a53d2a1371db9d40b595e0d`. It does not bundle the pretrained DistilBERT weights. The runner verifies all exact pinned teacher files under `/agent/workspace/recovery/teacher`; recover the public model without any account or paid service and validate the existing project's expected hashes:

```sh
cd /agent/workspace/recovery/phrase-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python - <<'PY'
from pathlib import Path
from cpu_sentiment.kd_cache import prepare_teacher,verify_assets
p=Path('../teacher');prepare_teacher(p);verify_assets(p)
PY
```

Before forensic recovery of an **interrupted copy**, inspect the live process, exclusive writer, source/data/cache locks, every `done.json` and `checkpoints/step-*/{state.pt,checkpoint.json}`, freeze and dev marker. Do not start duplicate workers or rerun completed arms. Exact original stage command:

```sh
cd /agent/workspace/recovery/phrase-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.phrase_target_train STAGE --data ../data --base ../candidate --tree-a ../tree-data/tree-a.txt --tree-b ../tree-data/tree-b.txt --out ../phrase-run-v2 --prior configs/repr-prespecified.json --control ../rdrop-run --teacher ../teacher --config configs/research-phrase-target-v1.json
```

Choose `STAGE` as `fit`, `freeze`, or `dev` only after state inspection. Fit refuses freeze/dev markers and skips hash-verified done arms; atomic checkpoint directories bind arm, seed, source lock, plan, model, optimizer and RNG trace with separate SHA256 metadata. Freeze requires four endpoints and paired RNG traces. Dev checks records/bundles against the frozen state before atomically committing prediction caches. Never erase markers or bypass changed hashes to force scoring. The frozen study hash is `623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a`.

`phrase_target_probe.py` accepts the same flags without a stage; it scores **training phrases**, not fresh held-out data. The original loader reads dev texts and labels to construct historical exclusion, and dev scores are reused; no claim of dev independence is appropriate. `../env/bin/python -m pytest -q` runs the offline tests when no training is active. Preserve the fixed seed201 independent-evaluation nominee and disclose inherited pretrained DistilBERT supervision and WordPiece.

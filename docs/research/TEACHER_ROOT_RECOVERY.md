# Teacher-root supplement recovery

This is a completed, adaptive supplement to the earlier consistency delivery. **Do not rerun completed arms or reinterpret reused SST dev as independent test.** The existing full consistency delivery must be restored and SHA-verified first using its manifest: https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt . Restore this supplement under `/agent/workspace/recovery` as `teacher-study` and `teacher-root-run`; it relies on the existing `rdrop-run`, `candidate`, `data`, and `env` from the earlier release. All this supplement's terminal model weights and optimizer/RNG snapshots are separately archived, as are its source and results.

The public pretrained DistilBERT teacher is **not bundled** in the supplement. To recover its exact open assets, run the following without opening any test split. `prepare_teacher` downloads the project's pinned asset revision and `verify_assets` checks every expected SHA256. Teacher use incurs CPU computation; no account or paid API is needed.

```sh
cd /agent/workspace/recovery/teacher-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python - <<'PY'
from pathlib import Path
from cpu_sentiment.kd_cache import prepare_teacher,verify_assets
p=Path('../teacher');prepare_teacher(p);verify_assets(p)
PY
../env/bin/python -m pytest -q
```

Source `teacher_root_ablation.py` contains exact identity, baseline-control and cache locks. Its `prepare` computes and caches teacher logits for training roots only and checks tokenizer equality. The delivered cache is bound to those root identities, teacher weights, and its own SHA256; do not recompute it if both cache files exist. Original runner commands below are for forensic recovery of an **interrupted copy only**, not for running the terminal release. Select stage only after checking worker processes, cache pair, lock, each `done.json`, freeze and dev marker. Never launch a second worker. Fit resumes from 16-batch atomic optimizer/RNG state, skips verified complete arms, and refuses after freeze. Freeze requires all arms. Dev is fixed to the frozen study and verifies prediction caches.

```sh
cd /agent/workspace/recovery/teacher-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.teacher_root_ablation STAGE --data ../data --base ../candidate --out ../teacher-root-run --prior configs/repr-prespecified.json
```

`STAGE` is `prepare`, `fit`, `freeze`, or `dev`, in that order, subject to state checks. The teacher and prior controls are fixed to `/agent/workspace/recovery/teacher` and `/agent/workspace/recovery/rdrop-run`. Changing code invalidates recorded locks. Treat optimizer files as trusted project artifacts only and load with `weights_only=True`.

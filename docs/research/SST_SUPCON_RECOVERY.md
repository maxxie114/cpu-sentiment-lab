# Completed SupCon study: reproduction and recovery

This release is terminal: both new arms have `done.json`, freeze and dev results. **Do not rerun completed arms or prior controls.** The source archive contains an additive overlay against PR #17 commit `d643b40a72d4178d0cf3c4af6f867e93987b899a`, plus study reports and locks; do not replace the repository with the local older baseline. The model archive preserves both full terminal inference bundles and both final optimizer/RNG `resume.pt` states. Load trusted optimizer snapshots only with `torch.load(..., weights_only=True)`.

The control freeze must be `703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f`, the new freeze `faf07fdeec1eab64d94bdd0b3d8c0dd015af5e2dff94bae91a89a56424166fe6`, and seed-201 weight SHA256 `48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a`. Verify all archives against this release's SHA256 manifest, then verify individual files against study locks and `done.json`. The earlier independent consistency source/models/optimizer release and controls are required: https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt . Previous teacher-root supplement: https://pub.hyperagent.com/api/published/pbf01MATGN3G5_QWQ7ZAF8E2CVA87H/SHA256SUMS.txt . Earlier artifacts are unchanged.

For the exact historical recovery layout, put the authorized PR #17 source plus this overlay in `/agent/workspace/recovery/supcon-study`, the fixed candidate at `/agent/workspace/recovery/candidate`, prior completed controls and dev prediction records at `/agent/workspace/recovery/rdrop-run`, and this release's `supcon-run` evidence plus model/optimizer bundle under `/agent/workspace/recovery/supcon-run`. The previous release contains pinned train and reused-dev recovery instructions. Retrieve only pinned train and dev inputs; do not fetch official tests. Install pinned requirements plus `pyarrow==19.0.1` into `/agent/workspace/recovery/env`.

Original stage commands, for forensic resume of an **interrupted copy** after checking process/lock/markers (not a request to rerun this completed study):

```sh
cd /agent/workspace/recovery/supcon-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.supcon_root STAGE --data ../data --base ../candidate --out ../supcon-run --prior configs/repr-prespecified.json
```

Choose `STAGE` as `audit`, `fit`, `freeze`, or `dev` after state inspection. `fit` resumes 16-batch atomic model/optimizer/RNG snapshots and checks completed-arm hashes; it refuses when freeze already exists. `freeze` requires both arms before dev; `dev` verifies bound freeze, models and prior controls. Never run two workers at once. A crash between creating a cache and its binding requires manual inspection; do not erase markers to force scoring.

Post-hoc analyses used the same fixed models and *reused historical train-internal* roots, after dev scoring. To reproduce only after preserving originals, consult `supcon_geometry.py` and `supcon_within.py`; their CLI accepts the same four path arguments as above. These analyses do not establish held-out generalization or proof of representational information loss.

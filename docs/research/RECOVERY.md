# Recovery and reproducibility

**Terminal state:** all six arms are complete. Do not rerun them after a timeout or re-score dev as a model-selection procedure. The released `freeze.json`, `done.json`, dev results, six model bundles, and six optimizer/RNG `resume.pt` snapshots are the authoritative completed outputs. The optimizer snapshots are included only to preserve exact terminal state; use `torch.load(..., weights_only=True)` and never load untrusted pickle files.

## Layout and integrity
From `/agent/workspace/recovery`, verify all downloads against the accompanying SHA256SUMS.txt, then extract the source/report archive, models archive, and optimizer archive there. They reconstruct `rdrop-study`, `candidate`, `rdrop-run`, and `anchor-run`. The adaptive module binds the prior study at the exact path `/agent/workspace/recovery/rdrop-run`; a different deployment path needs an explicitly documented source change, which invalidates its recorded lock. Individual bundle hashes are in each `arms/*/done.json`; the starting model hash is `48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a`. Both frozen records have hashes in the reports.

The archive includes the full additive source tree based on PR #15 commit `8319200a640e86ea1cffd9a2104bbc04c539e96b`, not merely the two changed modules. No secrets or project configuration from an outside account are included. Prior published release archives remain separately immutable. `rdrop-run/anchor.safetensors` and its JSON binding are cached predictions of the fixed seed-201 student on the train roots.

## Recover the environment and train/dev data only

```sh
cd /agent/workspace/recovery
python3 -m venv env
env/bin/python -m pip install -r rdrop-study/requirements.txt 'pyarrow==19.0.1'
cd rdrop-study
PYTHONPATH=src ../env/bin/python - <<'PY'
from pathlib import Path
from cpu_sentiment.data import SOURCE,HASHES,fetch_files
out=Path('../data')
fetch_files(out/'sst', SOURCE, {k:v for k,v in HASHES.items() if k.endswith(('.train','.dev'))})
fetch_files(out, 'https://huggingface.co/datasets/stanfordnlp/sst2/resolve/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data/', {'train-00000-of-00001.parquet':'c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09'})
PY
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m pytest -q
```

This explicitly fetches only train and previously reused dev, never test. `fetch_files` verifies exact pinned SHA256 values and the runner refuses `.test` files in the data directory. Other software dependency versions are pinned by `requirements.txt` plus pyarrow. Run tests only when training is not active.

## Exact recovery commands for an interrupted copy

These commands explain the original runner; **do not invoke against these terminal archived outputs**. Inspect the lock, every `done.json`, optimizer state, existing process, freeze, and dev marker first. Never run concurrent workers on one output. `fit` resumes at the last atomic 16-batch snapshot and skips hash-verified completed arms, but refuses if `freeze.json` exists. `freeze` requires all arms and no dev marker. `dev` verifies freeze and bundles and resumes per-model prediction files. The second study requires the intact first study, including its previously recorded dev predictions and frozen controls.

```sh
cd /agent/workspace/recovery/rdrop-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.rdrop_continuation STAGE --data ../data --base ../candidate --out ../rdrop-run --prior configs/repr-prespecified.json
../env/bin/python -m cpu_sentiment.anchor_ablation STAGE --data ../data --base ../candidate --out ../anchor-run --prior configs/repr-prespecified.json
```

`STAGE` is exactly `fit`, `freeze`, or `dev`, chosen only after inspecting state, in that order. The old runner did not check an OS-level exclusive lock: check actual live processes and never start a duplicate. The second study is adaptive, so report that fact; avoid fresh/held-out claims for either study's reused dev metrics.

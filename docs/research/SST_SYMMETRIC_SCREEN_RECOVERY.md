# Symmetric screening study recovery

All four 756-pair arms and reused-dev scoring are complete. Do not rerun completed arms, remove the freeze/dev marker or alter original records. This is an additive overlay on merged PR #25 `122ba7ccb8c4cc6204110847d99f65b92029338f`, not a full repository replacement. Verify the release SHA256 manifest, all checkpoint metadata and the frozen bundle tensor sets.

Restore prior seed201 candidate, approved train/internal/dev-only data, train-tree mirrors, pinned teacher assets, earlier frozen `phrase-run-v2`, and original frozen `coverage-run` via the earlier study manifests. The private prior `coverage-run/cohorts.json` is not redistributed. The PR25 coverage recovery guide describes rebuilding it from pinned train trees; its reconstructed SHA256 must be `71801c8b63f7d7b25175bbc3ca696008446c23adf0f8f5be2f89df77b74c`. Do not fetch or inspect original SST/IMDb/Yelp test inputs or answers.

Expected layout under `/agent/workspace/recovery`: `matched-study` (PR25 plus additive code), `matched-run` (this release's source/evidence, all bundles and checkpoints), `coverage-run`, `phrase-run-v2`, `candidate`, `data`, `tree-data`, `teacher` and `env`. Preserve `matched-run/precommit.json`, `precommit.zip`, its anonymously downloaded `precommit-public.zip`, `precommit-proof.json`, `selection.json`, `selection-lock.json`, `selection.zip`, its downloaded `selection-public.zip` and `selection-proof.json`. They bind the published source/input/runtime manifest and model-free selection to training; neither proves a blind or independently timestamped preregistration. No training phrase text is present in these public selection files. The original coverage teacher cache was deterministically replayed in that earlier post-run audit; it was created before that earlier study's local lock and has the previously disclosed provenance limitation.

For an **interrupted copy only**, inspect active processes, output lock, each completed `done.json`, all digest-bound checkpoints and freeze/dev markers before acting. Never run two writers or rerun a completed arm. The original command (stages `fit`, `freeze`, `dev`) was:

```sh
cd /agent/workspace/recovery/matched-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.phrase_symmetric_train STAGE --data ../data --base ../candidate --tree-a ../tree-data/tree-a.txt --tree-b ../tree-data/tree-b.txt --out ../matched-run --prior configs/repr-prespecified.json --teacher ../teacher --config configs/research-phrase-target-v1.json
```

`fit` refuses an existing freeze/dev marker, checks the precommit/source/input/runtime and published selection proof, validates and skips completed arms, and resumes atomic checkpointed optimizer/RNG states. Freeze verifies all four records, paired pre-forward traces **and** final RNG state equality; dev revalidates freeze/bundles before opening the repeated dev set. Never load untrusted optimizer state files. Use `../env/bin/python -m pytest -q` with the same environment for offline tests. Inherited source files must match the precommit manifest even if additional PR25 files exist. Original SST/IMDb/Yelp tests remain sealed; seed201 is the unchanged independent-evaluation nominee.

# Frozen binary composition study: recovery

All four new arms, freeze, reused-dev predictions and training-only diagnostic are terminal. **Do not rerun completed arms or erase freeze/dev markers.** This is an additive overlay to merged PR #21 commit `cc72e3eb486351b0b58f19096222b43c459eac0c`; do not replace PR21 with the earlier local tree. Verify every archive SHA256 and each model/checkpoint against the frozen records. `state.pt` files are trusted project optimizer/RNG checkpoints only: load with `torch.load(..., weights_only=True)`.

Restore the original fixed seed201 candidate, prior `rdrop-run` freeze and 6,047-root anchor from the previously verified [consistency manifest](https://pub.hyperagent.com/api/published/pbf01MATG99GJ_3ZR78K1Z3M3FK4MY/SHA256SUMS.txt), using its exact recovery instructions. Seed201 weights must hash `48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a`; anchor safetensors must hash `9996906496b6cb7c9b488b659f6dd3f5cdb16242f9a1b7d7ebe0bb5c55466b98`. Restore only pinned SST train/dev files and train parquet; **do not download any test split**.

The source archive does not redistribute SST tree text. Recover exactly the two train mirrors under `/agent/workspace/recovery/tree-data/tree-a.txt` and `tree-b.txt` with no other directory entries, each following the fixed URL and checking hash before use:

- A: https://raw.githubusercontent.com/dengfy/cs224d/9a02e4098baef1ccce8903f8a224a02f1d7fa239/assignment3/trees/train.txt — SHA256 `d6e3d5039319cd2efef820375f600fc154916b47de10dd07fe5494f7ce0559f7`
- B: https://raw.githubusercontent.com/erickrf/treernn/0400218d113c070c30fb0c3032f58f8a37b9618f/trees/train.txt — SHA256 `e2f3f41b0b1e6d4dddc0effe3bfc2d27ed8928079aa9a03d652311614fc5feb7`

Do not assume the mirrors' code licenses grant rights to redistribute corpus content. Place the PR21 source plus additive overlay in `/agent/workspace/recovery/composition-study`; prior `candidate`, `data`, `env`, `rdrop-run` in their previous locations; and released evidence/model/checkpoint archives into `/agent/workspace/recovery/composition-run-v2`. The exact locked data-audit selection must hash `af8cbafff1affe50aa2e83049f2093c2ae1ad7ee01a5a087384e2ea5d0489727`, triple selection digest `be0641b162b7380ab863f6582fa31c692ec1ca37e159d2198abf82165d0b914a`, and study freeze `c97c030c981bd1ac7c8041d3a466252a8dc9c381678b0236f046806b99604523`. The preserved `historical/composition-audit-v1` is audit-only, not training input; the v2 safety amendment is authoritative.

Only for forensic recovery of an interrupted copy, first inspect live processes, exclusive lock, every arm's `done.json` and `checkpoints/step-*/{state.pt,checkpoint.json}`, freeze, and dev marker. Never run concurrent workers or completed arms. Exact command pattern:

```sh
cd /agent/workspace/recovery/composition-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.composition_triples STAGE --data ../data --base ../candidate --tree-a ../tree-data/tree-a.txt --tree-b ../tree-data/tree-b.txt --out ../composition-run-v2 --prior configs/repr-prespecified.json --control ../rdrop-run --config configs/research-composition-triples-v1.json
```

Choose `STAGE` `fit`, `freeze`, or `dev` only after state inspection. Fit refuses existing freeze/dev and skips hash-verified completed arms; checkpoint directories are atomic with independent metadata hashes, arm/seed/source/plan identity and RNG traces. Freeze requires all four endpoints and paired RNG traces; dev verifies current records exactly match frozen records and atomically commits prediction caches. Preserve incomplete writes; never bypass markers to force scoring. `composition_probe.py` accepts the same path flags without a stage; its result is a post-hoc **training-triple** diagnostic, not fresh evaluation. Run `../env/bin/python -m pytest -q` offline only when no training is active.

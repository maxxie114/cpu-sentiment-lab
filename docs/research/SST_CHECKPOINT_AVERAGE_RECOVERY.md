# Checkpoint-averaging study recovery

All four averages, freeze and reused-dev scoring are complete. Do not overwrite or rerun them. The model bundles contain **no optimizer states**: the original step-16 and step-24 optimizer checkpoints belong to the previous symmetric study and remain available in its published seed-specific archives. This is an additive overlay for merged PR #26 `5f2e01335e2dd8de38516bb241c63e19dee32cd4`, not a full repository replacement. Verify all manifests and freeze hashes before use.

## Exact execution-copy caveat
The original averaging `sources()` guard requires an **exact** list of all `.py` modules and `test_*.py` files present in the original workspace. The full PR26 checkout has four additional mixture-study module/test files not included in that locked list. Consequently the clean PR26 overlay passes 146 functional tests, but the unmodified full PR26 tree intentionally **fails the original exact source-inventory validation**. Do not delete those files from the user's repo or silently weaken the guard.

For forensic validation use a **separate empty execution directory** under `/agent/workspace/recovery`, and extract only `overlay/` members of the original publicly verified [protocol archive](https://pub.hyperagent.com/api/published/pbf01MATT21FY_QVGHW7KSNP0XY3A4/protocol.zip) (SHA256 `5cd8eceed6a828d438d691ad1ccd2c7ac7b8bcade1b008f4e66220d2e5282688`). The source inventory passes from that private copy after placing the historical `docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md` from PR26 there, verifying SHA256 `92673a5b7364d4392a4ea633c123b35a6fe76d93d43f5a745fe32dca3781ef05`. That document is checked by a predecessor's hard-coded hash, but was not directly enumerated as an input/archive member by this averaging protocol: this is a provenance/recovery limitation, not a retroactive direct precommit.

In the original recovery exercise, the first full test run from the isolated source copy produced **140 passed, 2 failed** because the unrelated `configs/rft-prespecified.json` test fixture was missing. Adding that fixture from PR26, verified SHA256 `a2d3dbd25cca6896f1751ac0c31bf7569ecc291b1870805a6688ead8e9f50ba2`, led to **142 passed** and the exact averaging protocol revalidated. The fixture is for the broader suite and is not an averaging input. Record both the initial failure and fix; these supplemental files must not overwrite anything.

## Data and original commands
Expected `/agent/workspace/recovery` siblings include `average-run`, `matched-run`, `matched-release`, `coverage-run`, `phrase-run-v2`, `candidate`, `data`, `tree-data`, `teacher`, and `env`. Restore them from the prior [symmetric-study archive manifest](https://pub.hyperagent.com/api/published/pbf01MATS83G2_VMT2JDKAY338MSGJ/SHA256SUMS.txt) and the manifests linked in its recovery guide. In particular, `matched-release` needs its verified source/report and both intermediate-checkpoint ZIPs: the validation binds all four prior dev caches and step-16 states to those previously published archives. Raw private `coverage-run/cohorts.json` is not redistributed; the earlier guide gives a training-only reconstruction whose exact digest is pinned. Original SST/IMDb/Yelp tests remain sealed.

Preserve `average-run/protocol.json`, `protocol.zip`, its verified public download `protocol-public.zip`, `protocol-proof.json`, all four bundles/done files, `freeze.json`, and any `dev` marker/caches/report. The protocol validates exact source, input, runtime and public-download bytes; it is not a blind or independently timestamped preregistration.

For an **interrupted copy only**, inspect all processes, writer lock, arm/bundle/done records and freeze/dev markers before acting. Never run two writers or reconstruct an already completed bundle. Original stages `build`, `freeze`, `dev` (the initial `protocol` stage must not be repeated) used:

```sh
cd /agent/workspace/recovery/average-replay-study
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
../env/bin/python -m cpu_sentiment.checkpoint_average STAGE --data ../data --base ../candidate --tree-a ../tree-data/tree-a.txt --tree-b ../tree-data/tree-b.txt --out ../average-run --prior configs/repr-prespecified.json --teacher ../teacher --config configs/research-phrase-target-v1.json
```

`build` refuses freeze/dev and validates/skips completed bundles; an interrupted unbound artifact is preserved for manual inspection. Freeze independently reconstructs all four arithmetic averages and validates vocab/config; dev validates all four earlier controls before any new scoring. Never load untrusted optimizer-state files. The fixed seed201 independent-evaluation nominee and v0.5 deployment recommendation remain unchanged.

# Symmetric follow-up: post-run input-manifest and test correction

This addendum was created after selection, fitting, freeze and reused-dev scoring, following a delayed static review. It supplements the original evidence; do not rewrite the published precommit, selected indices, models, checkpoints, freeze, or result.

## Five metadata files were not direct precommit inputs
The public precommit's `inputs` map directly listed the two predecessor lock files and the principal tensors/cohort payload hashes, but it did **not** directly list these files:

- `coverage-run/teacher-broad.json`
- `coverage-run/reduced-feasibility.json`
- `coverage-run/feasibility.json`
- `coverage-run/amended-feasibility.json`
- `phrase-run-v2/teacher.json`

Therefore, the original manifest was **not a complete direct list of every metadata file read**. Some missing paths were checked by hard-coded source hashes or structural validation, but not all of their whole-file hashes were directly enumerated and enforced by the public precommit. A post-run audit compared their current bytes with the corresponding hashes recorded in the predecessor locks; those predecessor-lock files themselves were directly listed in the public precommit. All five also matched the later symmetric-study fit lock. The auditable result is `postfit-indirect-metadata-audit.json` (SHA256 `e630b803e8dda58078c819b86d55f42f95e5fa89cbabf6b269d23a0314e0177d`).

These **indirect bindings and post-run comparisons corroborate current content**. They do not make the original direct manifest complete, prove there was no transient substitution before a recorded fit lock, or create an independent timestamp. The earlier teacher-cache-generation provenance limitation and the separate parallel-feasibility-review timing erratum also remain. Future protocols should directly enumerate and enforce every file read, in addition to pinning complete runtime and source identities.

## Test coverage added after the run
The original clean PR25 overlay passed 136 tests. The original selector unit tests did not independently exercise both cross-tree exclusion directions and both broad-cohort neutral/opposing-label cases. A separate post-run test file adds two targeted synthetic regression tests for those conditions. A clean PR25 snapshot plus the original overlay and these two added tests passed **138 tests**. The 138-test result is post-run; do not describe those added tests as part of the original precommit or the pre-training 136-test suite. The prior independent audit also reconstructed and verified the actual selected cohort's complete opposite-tree sets and neutral/conflict checks, but that data audit does not substitute for every possible synthetic regression.

These findings do not demonstrate metadata substitution or an error in the stored models, and do not change the −0.17 pp reused-dev paired mean. No original SST/IMDb/Yelp test input or answer was opened for this audit. Seed201 remains the fixed independent-evaluation nominee, v0.5 the deployment recommendation, and no independent held-out generalization claim is made.

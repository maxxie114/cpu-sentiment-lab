# Lexical priming: public pre-fit record

Can a randomly initialized Transformer use pretrained lexical knowledge better if it studies the vocabulary before seeing the first sentence? The [design](lexical-prime/DESIGN.md) changes **one training stage**, not the teacher, task inputs, architecture, evaluation split or endpoint rule. The previously completed clean replay runs supply paired controls. The new students get additional training, so total compute is not matched. This package is a prospective execution lock **without a new accuracy result**, not a blind preregistration.

**Repository destination:** `experiments/lexical_transfer_v1/prefit/`. Add only this directory. Preserve earlier evidence, checksum fields and PR27 execution source. No private data, model tensors or access to hosted inference is required for the checks below.

```sh
sha256sum -c SHA256SUMS
python verify_prime_lock.py
# Optional cross-check: path to the earlier downloaded nine-arm results/evidence folder
python verify_prime_lock.py --parent-evidence /path/to/evidence
```

The checker is standard-library only. For the 29 synthetic tests use the pinned CPU environment, with the absolute paths of PR27 `src`, fresh `study` and `analysis-v1` evaluator on `PYTHONPATH`. Set OMP/MKL/OpenBLAS/NumExpr thread counts to two. Run offline from this extracted directory:

```sh
python -B -m pytest -q -p no:cacheprovider lexical-prime
```

[Tests](checks/tests.log) compare 12 analytic SGD steps to autograd, verify preserved special rows and RNG, reject aliasing, target drift, corrupted receipts and early evaluation, resume at all toy boundaries against an uninterrupted run, and validate a mock joint freeze, three new caches and a separate audit. The first local suite ran before the design document existed (one missing-file failure). The complete suite includes the file and a further changed-target guard. The [synthetic timing probe](lexical-prime/timing.json) sampled 48 expansion and 12 root shapes; 1,066.37 projected update seconds per seed including a conservative extra first step, 146.32 s for the longest estimated section, peak 1,086.96 MiB. The screen is machine-specific and not a promise.

## Inputs and verification boundary

- [Pinned PR27](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7), not the changing default branch.
- [Parent training source](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), SHA-256 `d749bf33f32dbbeb61be87774f811953ef8a0c7f5ab28b0607df10ee4c8d8b75`.
- [Parent evaluator](https://pub.hyperagent.com/api/published/pbf01MAV4J5PG_QEEJF442CDB3ZBH6/sst-fresh-evaluator-source-tests-v1.zip), SHA-256 `0133e8b21ad45697fb6c5f82bcedc1d13abbd523df1c49a2187d552cec8855ff`.
- [Parent results](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip), SHA-256 `0bdaaf91791ea4532ecb2b92abc62f144eb9b856390715bb785bd873a67cf95b`.
- [Shape source only](https://pub.hyperagent.com/api/published/pbf01MAVCQ144_WKQ5SB3AXY4FPCSP/sst-depth-six-prefit-v1.zip), original `probe.json` digest in `timing.json`.
- [Training-only lexical diagnostic](https://pub.hyperagent.com/api/published/pbf01MAVR3K2W_6JM8KMZF34HCCATC/sst-lexical-transfer-diagnostic-v1.zip), SHA-256 `69c14f86e850ccd3b2642dbd7044e1fde322fc278529ceb0a09f860333392edd`; the exact `diagnostic.json` is bound in the protocol.

For authorized private reproduction, `prime_study.py protocol` first revalidates the parent without scoring. Each `fit --seed S --segments K` requires the actual verified archive, protocol and their hashes, canonical private cache, original run, config, receipt, parent audit and source package. Use one writer and the next uncompleted seed only, with the storage reserve described in the design. `freeze` rechecks all three. Only then run `prime_eval.py score` once followed by `prime_eval.py audit` using the joint freeze digest and the new receipt digest. See each script's `--help` for argument names. Multiple independent private inputs are indispensable; an archive of aggregate evidence does not reproduce them. Neither a checksum nor a mock test independently validates performance.

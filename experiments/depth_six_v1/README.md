# SST depth comparison | Pre-fit source and execution lock

**Status: protocol and feasibility, not an accuracy result.** The candidate is a six-block, randomly initialized student. Three old clean-replay endpoints are locked controls. The study asks whether extra contextual computation improves the same teacher-supervised recipe at matched example exposure. No model state, raw text, target array, individual prediction or storage reference is included. See [the design](depth-v1/DESIGN.md) for the motivation, costs, estimand, controls and limits. [protocol.json](protocol.json) binds the three planned starts and all paired trace prefixes to the verified parent, input cache, code and runtime. A pre-fit protocol is not blind preregistration.

## Review and integration

Keep this archive together in a **new** experiment directory, not on top of earlier work. Do not overwrite the root README or edit the original `src/`, locked controls, verified execution archive or previous results. The same files can be reviewed without any private models. From this extracted directory, with absolute `PYTHONPATH` entries for PR27 `src/`, the fresh pre-fit `study/` and PR30 `analysis-v1/` (links and exact versions below), use:

```sh
sha256sum -c SHA256SUMS
python verify_depth_lock.py
python -m pytest -q -p no:cacheprovider depth-v1
```

`verify_depth_lock.py` requires only the standard library. The test suite requires the pinned CPU dependencies and imports listed in [DESIGN.md](depth-v1/DESIGN.md), not the historical models, datasets or credentials. `checks/` records the measured synthetic probe and test run. The source tests simulate a full freeze, audit and refusal of repeated scoring using artificial inputs.

| Input | Pin |
|---|---|
| [PR27](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7) | `8300039993b851443c2954937e7c1fd6b98653f7` |
| [Fresh study source](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) | `d749bf33f32dbbeb61be87774f811953ef8a0c7f5ab28b0607df10ee4c8d8b75` |
| [Evaluator source](https://pub.hyperagent.com/api/published/pbf01MAV4J5PG_QEEJF442CDB3ZBH6/sst-fresh-evaluator-source-tests-v1.zip) | `0133e8b21ad45697fb6c5f82bcedc1d13abbd523df1c49a2187d552cec8855ff` |
| [Parent results](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) | `0bdaaf91791ea4532ecb2b92abc62f144eb9b856390715bb785bd873a67cf95b` |

Only the future, all-three frozen analysis can describe how this treatment performed. Original test sets remain sealed. No public weights. This prospective comparison on a reused dev set cannot clear the independent release gate.

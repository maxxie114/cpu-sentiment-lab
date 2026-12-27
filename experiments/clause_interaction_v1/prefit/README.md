# Clause interaction transfer | pre-fit source and protocol

The [screen](https://pub.hyperagent.com/api/published/pbf01MAVWMRNT_SNDCR6Y3EZ1G43WW/sst-clause-interaction-screen-v1.zip) measured a large difference in how the teacher and one older student react to swapping two opinions after changing only “but” to “although”. Here the **same teacher scores, inputs, original labels and model** are used for a paired comparison. Only the interaction target changes. This pre-fit record contains **no new classification result**.

The [locked design](clause-transfer/DESIGN.md) separates the behavioral question on 284 reserved synthetic combinations from the primary question on repeatedly reused SST dev. The controls deliberately encourage zero interaction; a difference against those controls need not improve on the unmodified student. No test access, independent-validation claim, new release or assignment of human labels to synthetic examples.

## Verify without data

```sh
sha256sum -c SHA256SUMS
python verify_interaction_lock.py
```

Optional `--screen PATH --parent PATH` arguments specify the earlier extracted screen directory and [original full-root report](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip) JSON. The verifier checks the protocol and exact source pins, training and analysis counts, model identity and fixed screen gate.

For the 16 offline tests, use the pinned CPU dependencies in `protocol.json` and add absolute paths to the [PR27 source](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), [fresh study](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), [evaluation source](https://pub.hyperagent.com/api/published/pbf01MAV4J5PG_QEEJF442CDB3ZBH6/sst-fresh-evaluator-source-tests-v1.zip) and the earlier screen package to `PYTHONPATH`. Set CPU library thread counts to two. Run `python -B -m pytest -q -p no:cacheprovider clause-transfer`. Synthetic tests cover orthogonality, target isolation, recovery through the optimizer and RNG, corruption detection, all four toy fits, early-score refusal, joint freeze, a single mock scoring pass and independent interval checks. No actual data or model weights needed for tests.

The authorized operator workflow is `fit_interaction.py lock`, then `fit`, then `freeze`. Only after the joint freeze use `score_interaction.py score` followed by `audit` with the scoring receipt. Both scripts have `--help`; fitting requires the original input cache, approved teacher, screen private arrays, historical parent and evaluation evidence, pinned protocol and byte-identical source archive. Do not restart completed arms, erase interrupted work or repeat inference. The packages cannot reproduce unavailable private arrays. Integrate additively under `experiments/clause_interaction_v1/prefit/`.

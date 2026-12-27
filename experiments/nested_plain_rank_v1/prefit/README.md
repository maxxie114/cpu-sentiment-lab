# Plain ranking with an unchanged target distribution | pre-fit source

The earlier [student replication](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b) produced better standalone accuracy than rotation and ordinary training on four training folds. On the [subsequent diagnostic](https://pub.hyperagent.com/api/published/pbf01MAW4PWWC_RHVJG3TTZ5ACJXTC/sst-nested-lexical-proxy-audit-v1.zip) both lexical proxies tracked the changes. This experiment keeps the exact same ratio-derived probabilities in each stratum but uses a **fresh plain learner's ordering** to assign them. It does not train on either earlier diagnostic proxy's predictions.

Read [the fixed plan](rank-code/DESIGN.md) and [machine commitments](protocol.json). Fold 1 is exploratory and previously inspected. If the mean and changed-slot requirements do not both pass with both solvers, the study stops before any student training. Otherwise only two new plain-ranked students may run. The only measurements in this package are prior input commitments and synthetic checks. No outcomes of the proposed intervention. No training data, checkpoints, private recovery pointers or new benchmark claims.

### Portable comparison

```sh
sha256sum -c SHA256SUMS
python -B verify_order_lock.py
# Optional prior-record comparisons:
python -B verify_order_lock.py --parent /path/to/PR67/results \
  --proposal /path/to/proxy-audit/NEXT.md --baseline /path/to/PR54/protocol.json \
  --nested /path/to/PR64/protocol.json --lexical /path/to/PR63/prefit/protocol.json
```

For the 30 artificial CPU tests use the previously pinned libraries with two math threads. Put absolute paths to the following directories on `PYTHONPATH`, in order: [PR66 `nr-code`](https://pub.hyperagent.com/api/published/pbf01MAW2M3SN_0PK1A3ADK6YQ4S49/sst-nested-replication-prefit-v1.zip), [PR64 `nested-student`](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip), [PR63 `nb-complement`](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip), the pinned [PR27 `src`](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), the same `fresh` CPU helpers as in PR66, [PR53](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip) and [PR54 `span-net`](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip).

```sh
python -B -m pytest -q -p no:cacheprovider rank-code
```

The tests cover altered within-stratum order, singleton and tie handling, exclusion of entire components, solver, storage and ledger checks, both admission outcomes and synthetic training through joint freeze and one-time scoring. A negative test initially detected that the separately implemented interval computation was not invoked in the audit. It was connected and all tests rerun before the actual lock. No real fit preceded the correction.

### Authorized operator only

The optional public parent checks consume the [PR67 result](https://pub.hyperagent.com/api/published/pbf01MAW49NN5_80P51TQJNQ5WEBA7/sst-nested-replication-results-v1.zip) and earlier source commitments. Executing the study itself requires the original private roster, inner margins and earlier terminal traces. Never run that step for CI or integration. `ordered.py` provides `lock`, `targets`, conditional `fit`, `freeze`; `assess.py` provides `score`, `audit`. Use `--help` for path and hash arguments. Use absolute paths for the private runner. Inside a fresh protocol and run directory the fixed PR66 engine handles the new probability stream under its internal `aligned` slot. Logical arms, paths and evaluation records are `plain_rank`. Previously trained students are never re-scored. Suggested location: `experiments/nested_plain_rank_v1/prefit/`.

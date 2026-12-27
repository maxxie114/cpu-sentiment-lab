# Can reweighting dense families of training phrases help the student?

This [one-fold method screen](family-weight/DESIGN.md) compares an intact weighting rule with a rotated assignment of **the very same weights** and two prior unweighted endpoints. All methods share the earlier training roster. No additional query overlap is introduced. The weight routine takes only retained training inputs and their own phrase labels. The root groups are proxies from exact token containment, not an assertion of source-tree identity.

The [input check](family-weight/feasibility.json) finds 31,577 eligible phrases across 4,626 nonempty groups. Family weighting reduces variation in each group's total eligible phrase weight. Whether it changes accuracy remains unknown. Fold 0 is the unique existing matched-block fold identical to the stricter fully purged roster. All prior outcomes are known, the new ones are not. This is not independent validation. No development, internal or test split is used. The randomly initialized model inherits the existing pretrained WordPiece vocabulary, not teacher outputs or pretrained weights.

## Check the lock

```sh
sha256sum -c SHA256SUMS
python -B verify_family_lock.py
# External comparisons against the two earlier extracted archives
python -B verify_family_lock.py --previous /path/to/PR55/evidence --sparse /path/to/PR53/aggregate.json
```

The standard-library checker verifies the six source/design files, an unchanged input census, control and design pins, and optionally seven historical PR55 evidence files plus the PR53 result. The exact earlier ZIPs are [PR55 results](https://pub.hyperagent.com/api/published/pbf01MAVZEN2M_PQ6QX77HM9MV21KR/sst-training-span-transformer-results-v1.zip), [PR54 prefit](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip), [PR53 sparse audit](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip) and [fresh CPU helpers](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip).

For **24 synthetic offline tests**, use the pinned packages in `protocol.json`, two CPU threads, and absolute `PYTHONPATH` entries for [PR27 `src`](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), the earlier fresh helper and test directory, PR53 (`span_probe.py`), and PR54 `span-net` (`net_core.py`, `net_study.py`, `net_eval.py`). Run `python -B -m pytest -q -p no:cacheprovider family-weight`. Includes deterministic interrupted restoration, identical dropout streams, class and length strata checks, drift rejection and a complete mock freeze with no historical prediction pass.

## Private operator order

Only the authorized operator with the clean training arrays and cached prior responses can run actual fits. `fw.py lock` binds the files and plans without training. `fw.py fit --limit 4` requires the exact published package and local protocol and an exclusive writer. A completed arm is never restarted. `fw.py freeze` validates every state before any score. `fw_eval.py score` and `fw_eval.py audit` take the freeze and receipt digests; see `--help`. Use a fresh output directory and never reuse incomplete scoring output. No model bytes, row-level labels, text, tokens, per-example predictions or private references are included in this archive. Suggested location: `experiments/training_family_weight_v1/prefit/`.

# Nested student replication | source and pre-fit commitments

The [pilot](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5ab90ad67a707bc23f84482186c55eadfc0fcf1d) found a one-fold advantage for using cross-fitted lexical probabilities during student training. The [new plan](nr-code/DESIGN.md) asks whether the effect repeats on **all four remaining training folds**. Fold 0 contributes no evaluation outcomes. Neither a lexical model nor an ensemble will be used at prediction time. No official validation, internal historical set or test files are involved. This package has no new model outcomes or weights.

The other folds each retained one or two exposed phrase incidences under the previous matched design. We remove those six incidences and train **fresh ordinary students** as well as aligned and rotated students on exactly the same rows. The [roster census](nr-code/rosters.json) fixes the memberships, component-based inner folds, rotation and shuffle commitments. A frozen PR64 compatibility field named `matched_block` carries the **new purged slot hash** in the target helper; the parent and purged fit hashes are tested explicitly. The historical student controls are not reused.

### Portable checks

```sh
sha256sum -c SHA256SUMS
python -B verify_rep_lock.py
# Optional external pin and cohort checks
python -B verify_rep_lock.py --pilot /path/to/PR64/protocol.json \
  --student /path/to/PR54/protocol.json --sparse /path/to/PR53/aggregate.json \
  --lexical /path/to/PR63/prefit/protocol.json
```

For the **29 synthetic tests**, use the pinned CPU packages, pytest and two CPU math-library threads. Put the following absolute directories on `PYTHONPATH`: [PR64 `nested-student`](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip), [PR63 `nb-complement`](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip), [PR27 `src`](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), [fresh CPU helpers](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), [PR53](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip) and [PR54 `span-net`](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip). Run `python -B -m pytest -q -p no:cacheprovider nr-code`. The first mock test run exposed a missing test-only scorer import. It was corrected before any real fitting. The final suite flips inner query labels, checks ordinary updates against the original implementation, and exercises 20 synthetic teachers and 24 mock student endpoints through a single full scoring and audit cycle.

For authorized local operators with the previous clean roster, `replicate.py lock` binds a new workspace. `replicate.py targets` and `replicate.py fit --limit 24` use the verified archive and sealed target panel. The writer refuses a partial arm and never repeats a completed one. `replicate.py freeze` must precede `rep_eval.py score` once and `rep_eval.py audit` using the receipt. See `--help`. The original `rosters.py` is included as the provenance of the structural preflight, not an additional execution step. It is relative to the research workspace and should not be run during integration. The scorer uses only the individual trained Transformers. No per-example inputs, probabilities, logits, weights or recovery identifiers are included. Suggested destination: `experiments/nested_lexical_replication_v1/prefit/`.

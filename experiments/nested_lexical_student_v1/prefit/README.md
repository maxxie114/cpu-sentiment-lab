# Nested lexical supervision | pre-fit design and offline source

A linear diagnostic previously found signal complementary to the compact Transformer. **This time the evaluated model is a single Transformer.** A new set of lexical models teaches it during fitting only. No lexical output, pooling or extra input is used at student inference. The outcomes are not known in this package. See the [complete fixed design](nested-student/DESIGN.md) and [structural census](nested-student/structure.json).

### Why fresh targets are necessary

Reusing previous out-of-fold margins would be unsafe: teachers from other outer folds could have seen this fold's omitted roots. Instead the new teachers use only the 56,863 fit examples from the one fully purged matched fold. All rows linked by exact qualifying containment, or identical content multisets, stay together in an inner fold. Two algorithms agreed on 18,611 connected groups. Both the aligned and shifted targets for a row must come from a fold that omitted its entire group. This is a token-based protection, not full source independence. Previous outcomes for this **training** fold are already known. No development or test data are used. A positive result would justify considering replication, not a benchmark claim or publishing weights.

### Offline verification

```sh
sha256sum -c SHA256SUMS
python -B verify_nested_lock.py
# Optional exact comparisons against extracted earlier packages:
python -B verify_nested_lock.py --sparse /path/to/PR53/aggregate.json \
  --previous /path/to/PR55/evidence --family /path/to/PR58/protocol.json \
  --lexical /path/to/lexical-complement/prefit
```

The lock verifier uses only the standard library. To run all **29 CPU tests**, use the versions pinned by the protocol or compatible dependencies; cap CPU math libraries at two threads. Supply these absolute `PYTHONPATH` entries: the [lexical pre-fit `nb-complement` directory](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip), [PR27 `src`](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), the [fresh CPU helper and test directory](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), [PR53](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip), [PR54 `span-net`](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip), and [PR58 `family-weight`](https://pub.hyperagent.com/api/published/pbf01MAW04538_ZEN43PSBQ2QYFEEG/sst-family-weight-prefit-v1.zip). Keep the parent protocol JSON next to its corresponding subdirectory. Run `python -B -m pytest -q -p no:cacheprovider nested-student`. [PR55 aggregate evidence](https://pub.hyperagent.com/api/published/pbf01MAVZEN2M_PQ6QX77HM9MV21KR/sst-training-span-transformer-results-v1.zip).

The synthetic tests include inverting the labels in an inner query fold and confirming its aligned probabilities remain bitwise identical. They also exercise cross-fold control rejection, an entire toy fit and one-shot scoring sequence, and state-corruption detection. Before the real protocol was bound, two synthetic fixture issues (old attribute and marker names) were corrected. An initial lock attempt then rejected two unequal parent file lists: the lexical study has six score pins whereas PR58 also pins the training ledger. The checker now requires each exact schema, verifies all seven records against PR55, and tests that every modified pin is rejected. No real inner fit or student update occurred during those failed attempts; no earlier evidence was changed.

### Private operator only

The recorded pilot used synthetic inputs and labels at representative training lengths, not actual scores. First `nested.py lock`, then `nested.py targets` with the published ZIP and protocol pin, then `nested.py fit --limit 4` with the sealed targets digest, then `nested.py freeze`. Use `nested_eval.py score` only once, then `nested_eval.py audit` with the receipt. See `--help`. All data and model work is private; the earlier study's prediction files are **not** training inputs. The only old predictions read at evaluation are the two unweighted student controls. The trainer uses PR54 scheduling/serialization and the evaluator adapts PR58 accounting. No family weights are used. Retain the midpoint trace only, not an interim model; a partial fit cannot be automatically resumed. No samples, raw IDs, probabilities, logits, tensors or private recovery references are distributed. Suggested destination: `experiments/nested_lexical_student_v1/prefit/`.

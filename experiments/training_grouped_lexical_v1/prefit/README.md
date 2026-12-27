# Whole-component sparse diagnostic • pre-fit package

**Question:** On the same 4,872 training queries, how does a fixed lexical classifier fare when entire textual components are withheld instead of purging only qualifying phrases? The five grouped fits will also be summarized over all 6,047 roots. They will use 52,968 fit rows per block. The historical comparator used different fit sizes and assignments. This is a diagnostic of a changed split, not a clean causal estimate, a Transformer score or independent validation.

The [plan](PLAN.md) fixes the ratio learner as primary, plain as secondary, exact methods and solver checks, all five blocks and the ten-cell joint freeze. [Protocol](protocol.json) binds memberships, source and runtime. No class balance or outcomes were used to allocate the blocks. Historical pilot margins cannot be comparators. There is no parameter search or new neural fit. WordPiece segmentation is inherited; no pretrained weights or teacher predictions are used.

### Portable checks

```sh
sha256sum -c SHA256SUMS
python -B verify_design.py
# Optional parent verification; supply all three after extracting the original archives:
python -B verify_design.py --lexical /path/to/PR63/results --structural /path/to/PR72 \
  --membership /path/to/component-sensitivity/membership.json
# Python with NumPy and SciPy, synthetic examples only:
python -B -m unittest -v test_grouped
```

Public parents: [PR63 results](https://pub.hyperagent.com/api/published/pbf01MAW1PDH1_FMS1EWAAJVQFC0EX/sst-lexical-complement-results-v1.zip), [PR72 structural audit](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip), [component sensitivity](https://pub.hyperagent.com/api/published/pbf01MAW5Y7CB_ZXYTZ52B81DRMV08/sst-training-component-sensitivity-v1.zip). The unchanged [PR63 source](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip) supplies `linear.py`.

### Restricted operator steps, not CI

`grouped.py lock` reconstructs the assignment from private training content only, compares both allocation implementations and checks the previous membership receipt. `grouped.py fit` binds this same protocol and the verified pre-fit ZIP, then opens original training labels, checks an independent row reconstruction and runs all ten cells in order. `compare.py` requires the joint freeze digest and the earlier private PR63 purged arrays. Use `--help` for arguments. The operator additionally needs the [PR53 reader](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip), [PR64 components helper](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) and [training-content reader](https://pub.hyperagent.com/api/published/pbf01MAW5DQWV_YSTMJ6EQN7B4WAXB/sst-training-pair-novelty-v1.zip). Keep private margins and training examples outside the repository. No changes to the execution base, nomination, deployment recommendation or release gate. Suggested destination: `experiments/training_grouped_lexical_v1/prefit/`.

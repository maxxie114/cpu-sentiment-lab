# Does keeping every rootless component help the grouped lexical baseline?

**A single change to the training roster.** The earlier grouped split withheld entire components, including groups that contain no sentence root. Here each such group stays in training in every block. We keep the exact same held sentence queries and all root-bearing groups in their original blocks. No fit can touch a query component under the specified graph. This is a controlled lexical diagnostic on the original training roster, not a new Transformer, benchmark or release.

[Fixed analysis plan](PLAN.md) · [Locked memberships and source hashes](protocol.json) · [Synthetic checks](tests.log)

| Block | Unchanged queries | Previously withheld rootless rows restored | New fit |
|---|---:|---:|---:|
| 0 | 1,210 | 4,482 | 57,450 |
| 1 | 1,209 | 3,381 | 56,349 |
| 2 | 1,210 | 3,511 | 56,479 |
| 3 | 1,209 | 3,382 | 56,350 |
| 4 | 1,209 | 3,319 | 56,287 |

The primary comparison is the paired change for the fixed ratio learner on **6,047 roots**. The separate 4,872-root comparison tracks how much of the earlier 67-decision deficit is recovered, without using the pilot's predictions. Plain is secondary, not a fallback. The previous fit outputs are frozen controls, never training targets. Pretrained WordPiece segmentation only. No neural teacher or checkpoint use.

## Checks

```sh
sha256sum -c SHA256SUMS
python -B check_plan.py
# With all four public parent inputs extracted:
python -B check_plan.py --grouped /path/to/grouped/results --structural /path/to/PR72 \
  --lexical /path/to/PR63/results --membership /path/to/component-sensitivity/membership.json
# NumPy and SciPy; all examples are synthetic:
python -B -m unittest -v test_policy
```

The standard-library check validates the published commitments, not the private data. Public parents: [grouped results](https://pub.hyperagent.com/api/published/pbf01MAW6A10D_RT43EFAJJJPF9MQJ/sst-grouped-lexical-results-v1.zip), [PR72 graph](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip), [PR63 results](https://pub.hyperagent.com/api/published/pbf01MAW1PDH1_FMS1EWAAJVQFC0EX/sst-lexical-complement-results-v1.zip), [component membership](https://pub.hyperagent.com/api/published/pbf01MAW5Y7CB_ZXYTZ52B81DRMV08/sst-training-component-sensitivity-v1.zip).

The operator imports the unchanged `linear.py`, `grouped.py`, `verify_design.py` and `compare.py` from the [previous design](https://pub.hyperagent.com/api/published/pbf01MAW66A4S_FSTJKM3VAR0D0ABF/sst-grouped-lexical-prefit-v1.zip) as libraries. Do not invoke their older experiment entry points. Only `restore_rows.py lock`, `restore_rows.py fit` and `contrast.py` implement the new study. Use `--help` for arguments. The operator also requires original private training and solver caches, [PR53 roster source](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip), the [PR64 graph helper](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) and the [training-content reader](https://pub.hyperagent.com/api/published/pbf01MAW5DQWV_YSTMJ6EQN7B4WAXB/sst-training-pair-novelty-v1.zip). Fit work is not CI. No inputs, row outputs or private references are bundled. Suggested destination: `experiments/training_rootless_control_v1/prefit/`.

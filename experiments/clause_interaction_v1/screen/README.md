# Does the order of two opinions matter differently after “but” and “although”?

**The local teacher changed its response substantially with the connective. The older student barely changed on average.** In 1,133 counterbalanced training-derived sets the mean interaction was **+0.50682** for SST-2 DistilBERT and **+0.00304** for the `old-l2sp-461` Transformer. All three pre-specified screening criteria passed. This licenses a separate controlled research comparison under the design, **not a model release or an accuracy claim**.

The 4,532 newly constructed inputs had **no human sentence labels**. The source judgments were used only to pair one positive and one negative training fragment of the same WordPiece length. Both models had prior exposure to the training domain. No original development sentence, independent evaluation sentence or test sentence was scored. Original train/dev mirror text was used only for exact overlap rejection. All 284 reserved source pairs remained unscored. No previously scored input was intentionally replayed; exclusions cover the specific sources in the [screening design](DESIGN.md), not unknown upstream corpora or sealed tests.

## How to read the signal

Let N and P denote negative and positive source fragments. For each connective, compare `N, connective P` with `P, connective N`. Both have exactly the same tokens in different orders. Let `D` be half the first signed score minus half the second, where the signed score is `tanh((positive_logit − negative_logit)/5)`. The main quantity is **I = (D_but − D_although)/2**. A pure token bag cannot produce it. A model can also show many order reversals without responding differently to the two connectives. This is why reversal counts alone are insufficient.

| Quantity | Teacher | Student |
|---|---:|---:|
| Mean D, “but” | +0.64845 | −0.01726 |
| Mean D, “although” | −0.36519 | −0.02335 |
| Mean I | +0.50682 | +0.00304 |
| Median I | +0.50242 | +0.00086 |
| Strictly positive I | 1,131 / 1,133 | 626 / 1,133 |
| Both D_but > 0 and D_although < 0 | 1,082 | 82 |
| Hard-label change after swapping, “but” | 904 | 212 |
| Hard-label change after swapping, “although” | 501 | 192 |

Mean teacher minus student I was **+0.50378**; median +0.50136. Teacher I exceeded student I in 1,127 pairs. The teacher exceeded the fixed mean threshold of 0.10, the 70% positive-direction threshold and the 0.05 teacher–student gap. These thresholds were fixed in a local lock before either scoring pass; this is not an independently timestamped preregistration. The teacher may itself be applying a shortcut. Some joined snippets are awkward or incoherent, and natural mixed reviews need not emphasize either clause in a fixed way. The result does not show that the teacher is right, that the student is wrong, or that matching the behavior improves SST.

## Provenance and limits

The [input roster](protocol.json) uses the earlier training cache and pinned WordPiece vocabulary. `rebuild.py` independently reproduced both token digests and the 2,834 distinct source indices. `clause_run.py` restricts model scoring to the fixed 1,133 training pairs. The [teacher](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13) is pretrained and SST-2-fine-tuned; the distinct [student](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip) inherits pretrained supervision and vocabulary but has random-initialization lineage. The screen does not authorize any use of held-out labels.

The two CPU passes took 71.86 wall seconds including model loading and array saves, 139.80 process CPU seconds and 843.82 MiB process peak RSS. Roster verification, testing, audit and storage transfers are separate. [Report](report.json) · [Receipt](receipt.json) · [Independent arithmetic](audit.json) · [Independent roster](roster-audit.json). Scalar logistic calculations on the saved 9,064 two-class vectors reproduced every count and the decision, with maximum absolute summary difference 2.23 × 10⁻¹⁶ or less. Private arrays, source sentences and learned tensors are excluded from this package.

```sh
sha256sum -c SHA256SUMS
python verify_clause.py
python -B -m unittest -q test_public
# With the pinned offline CPU environment:
python -B -m pytest -q -p no:cacheprovider
```

The first three checks need only standard tools. The full set of 20 tests uses the pinned CPU environment, [PR27 `src`](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src) and the [fresh training source](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) on `PYTHONPATH`. An authorized private operator needs the original cache, train/dev-only SST files, pinned teacher and earlier full-root bundles. `clause_run.py --help` lists the separate `lock`, `screen` and `audit` stages. Never rerun a completed screen. The public checker cannot regenerate private responses. Suggested location: `experiments/clause_interaction_v1/screen/`.

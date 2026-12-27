# Lexical projection probe | training roots only

**Full 768-coordinate input embeddings gave the ridge head 74 more correct training-fold decisions than the 256 leading coordinates.** The full view agreed with 5,028/6,047 human training labels (83.15%); the leading view agreed with 4,954 (81.92%). The difference is **+1.224 percentage points** from raw counts. The direction was the same in all five folds. Rounding the leading projection to the exact cached float16 representation did not change a single prediction.

**This is neither student accuracy nor independent validation.** The five-way split withholds each training sentence from its fitted linear head, not from the teacher’s upstream SST-2 fine-tuning. All sentences are original training roots. No dev, internal, SST test, IMDb or Yelp data, previously trained student features, sentence logits or neural forward passes enter the probe. The method was chosen after the lexical priming results were known. The preceding [lexical priming comparison](https://pub.hyperagent.com/api/published/pbf01MAVVXX8F_ZBCJ5T0ERXTB8M1S/sst-lexical-prime-results-v1.zip) is a different question on different data.

| Frozen feature view | Correct / 6,047 | Agreement | Fixed / lost vs leading | Signed-score MSE |
|---|---:|---:|---:|---:|
| Full centered teacher (768) | 5,028 | 83.15% | 212 / 138 | 0.5435 |
| Leading PCA (256) | 4,954 | 81.92% | 0 / 0 | 0.5603 |
| Persisted float16 projection | 4,954 | 81.92% | 0 / 0 | 0.5603 |
| Remaining PCA (512) | 4,441 | 73.44% | 500 / 1,013 | 0.7224 |
| Leading PCA, token IDs shuffled | 3,862 | 63.87% | 464 / 1,556 | 0.8794 |
| Sparse WordPiece counts | 4,506 | 74.52% | 444 / 892 | 0.7344 |

The leading components retain 66.01% of centered vocabulary variance. Against that view, the full view gains **14, 15, 14, 14 and 17** correct training-fold decisions out of 1,175, 1,244, 1,205, 1,209 and 1,214, respectively. The full and leading scores are highly correlated (0.9786). The result motivates preserving task-relevant directions outside the PCA target, but does not isolate dimensionality from regularization, prove that any particular component caused the difference or warrant a new model claim. The training sets overlap across folds.

## What was measured

The [fixed design](DESIGN.md) uses 139,747 content occurrences from the 6,047 clean training roots. There were 6,047 distinct content-ID multisets. For each view, sum the token vectors and divide by the square root of content length. Fit only on the other four folds with an unpenalized intercept, targets ±1 and L2 penalty equal to the centered design's squared Frobenius norm divided by 1,024. No tuning or threshold search. The representation cannot model order. MSE uses raw scores, not probabilities. The teacher is the [pinned pretrained SST-2 DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13). The earlier [PCA projection](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/src/cpu_sentiment/repr_data.py#L155-L159) was reproduced exactly after rounding.

The first implementation used sparse pooling and normal equations for dense views. The [second route](independent.py) rebuilt groups with a different encoding implementation, independently recomputed the eigenspace in float64, accumulated token vectors directly and fitted by centered SVD. It reproduced the primary counts, every fold count and all paired correction totals for the full, leading and persisted views. Maximum absolute MSE discrepancy was under 1.6e−7. Neither method used held-out data. [Measurements](aggregate.json) · [Cross-check](second.json)

```sh
sha256sum -c SHA256SUMS
python verify_readout.py
python -B -m unittest -q test_verify_readout
# With the pinned CPU dependencies: all 12 tests, including numeric fixtures
python -B -m pytest -q -p no:cacheprovider
```

The standard-library checker verifies hashes and arithmetic, not private arrays. An authorized operator can regenerate the analysis on two offline threads using `readout.py --teacher FILE --cache CACHE --out NEW_JSON`, then `independent.py --teacher FILE --cache CACHE --aggregate ORIGINAL_JSON --out NEW_CHECK_JSON` with the frozen [parent training cache specification](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip). Use the published aggregate as `ORIGINAL_JSON` because its pin includes measurements of runtime. The archive includes no embeddings, model parameters, per-sentence predictions, text or labels. Suggested path: `experiments/lexical_transport_v1/readout/`.

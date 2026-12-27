# Clause training changed more than the targeted behavior

**The two training shuffles produced a similar full-minus-null parameter change (cosine 0.876). The change common to all four arms accounted for 76.73% of their mean squared displacement from the parent.** Those are findings about parameters, not accuracy or explanations for the earlier loss on SST. No model was run forward, modified, trained or evaluated in this audit.

The [prior controlled comparison](https://pub.hyperagent.com/api/published/pbf01MAVXC4J7_PY6FTN6R3P8VHFTY/sst-clause-interaction-results-v1.zip) taught a difference in responses to “but” and “although” on artificial combinations. Full and null continuations nevertheless scored below their common parent on repeatedly reused SST dev. The null condition encouraged zero interaction; it was **not** a no-training control. The earlier outcomes were known. This [measurement plan](DESIGN.md) was written locally before calculating displacements; it is not a blind or externally timestamped registration.

## What repeated across shuffles?

For each shuffle, let T and N be the full and null displacements from `old-l2sp-461`. Measure their midpoint C and full difference D = T − N. Decompose all four displacements into the grand mean G, shuffle S, common half-contrast A and target-by-shuffle interaction X. The shares below divide each component's squared norm by the mean squared distance from the parent. They sum to 100% before rounding. They are **not** percentages of predictive performance explained.

| Update | G | S | A | X | Cosine of D across shuffles | Cosine of C across shuffles |
|---:|---:|---:|---:|---:|---:|---:|
| 71 | 85.51% | 9.48% | 4.49% | 0.53% | 0.791 | 0.800 |
| 142 | 78.68% | 6.73% | 13.52% | 1.06% | 0.855 | 0.843 |
| 213 | 76.87% | 5.25% | 16.73% | 1.16% | 0.871 | 0.872 |
| **284** | **76.73%** | **4.80%** | **17.32%** | **1.14%** | **0.876** | **0.882** |

At the terminal step the two D lengths were 3.4565 and 3.4050; the C lengths were 3.6325 and 3.5767. The within-shuffle cosines of C and D were 0.211 and 0.218. The pooled G and A had cosine **0.2155**. Removing the projection of A onto G would retain **95.36% of A's squared length**. This is an arithmetic projection, not a new checkpoint or prediction. The value of A cannot isolate semantic knowledge from the optimizer, clipping, loss scale and other consequences of changed training targets.

| Terminal group | Coordinates | D cosine across shuffles | G share | A share |
|---|---:|---:|---:|---:|
| Position table | 16,384 | 0.937 | 74.23% | 21.62% |
| LayerNorm coefficients | 5,120 | 0.938 | 78.47% | 17.90% |
| Encoder block 1, excluding norms | 526,080 | 0.884 | 77.25% | 16.61% |
| Encoder block 2, excluding norms | 526,080 | 0.866 | 75.66% | 17.79% |
| Encoder block 3, excluding norms | 526,080 | 0.866 | 78.47% | 15.89% |
| Classifier linear layers | 197,378 | 0.902 | 74.18% | 21.19% |

All 1,797,122 unfrozen coordinates enter the whole-network measurement. The 7,813,632 frozen token coordinates were checked and excluded. The displacement is not confined to position embeddings. Measures depend on this parameterization. The two shuffles share their pretrained-supervised random-initialization-lineage parent, examples and task schedule, so they cannot establish replication across independent initializations. The study inherits pretrained WordPiece and SST-2 DistilBERT target knowledge.

## Decision and verification

The terminal whole-vector screen passed all three engineering thresholds: D cosine ≥0.50, G share ≥25%, and retained A squared length ≥75%. It warrants **at most a separate controlled study**. These measurements do not show that the common change was harmful, or that subtracting anything will transfer the behavior or improve accuracy. No development inputs or outputs, internal split, or original SST, IMDb or Yelp tests were used. No promotion or change to seed201 or v0.5.

[Direct computation](geometry.py) hashes each payload before CPU-only restricted tensor loading. It checks the 16 record links, paired random-stream commitments, frozen rows, tensor digests and four final models against the [pre-fit protocol](https://pub.hyperagent.com/api/published/pbf01MAVWRQH2_XG0MTSJWEZX62PAA/sst-clause-interaction-prefit-v1.zip) and [published execution evidence](https://pub.hyperagent.com/api/published/pbf01MAVXC4J7_PY6FTN6R3P8VHFTY/sst-clause-interaction-results-v1.zip). [Separate implementation](distance_check.py) uses the first twelve payloads plus four final safetensor bundles. It calculates ten squared distances for each group and step and reconstructs inner products by polarization. The two float64 reductions agreed to **3.56 × 10⁻¹⁵** maximum absolute error over 448 matrix entries. This cross-check addresses arithmetic, not independent data. [Direct summaries](geometry.json) · [Distance summaries](distances.json)

```sh
sha256sum -c SHA256SUMS
python -B verify_geometry.py
python -B -m unittest -q test_geometry
```

The public verifier and 14 tests use only the standard library. Add `--evidence PATH` pointing at `evidence/` in the extracted clause results ZIP to check all three external pins. The verifier recomputes the summaries from the distance records; the raw training states are not distributed. With the original private inputs and pinned CPU environment, `geometry.py` and `distance_check.py` take `--study` (training directory), `--execution` (published execution JSON), `--parent` (immutable parent safetensors) and `--out` (new file); `distance_check.py` additionally takes `--measurement` pointing at the original `geometry.json` because that digest includes timing. Always verify hashes before reading a private checkpoint. Public files include no tensors, individual outputs, source sentences or private references. Suggested integration: `experiments/clause_interaction_v1/geometry/`, additive only.

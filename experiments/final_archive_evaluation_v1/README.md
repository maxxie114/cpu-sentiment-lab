# Final evaluation of the 30 archived Transformers

Completed 2026-12-28T02:29:58Z. Evaluation only; no additional training or Hyperagent execution.

All 30 immutable endpoints were evaluated locally on their original component-held-out SST training-root folds. Both independent analysis implementations agree on all results (floating-point tolerance 1e-12). This is a separate archival evaluation; it does not certify recovery of the original private execution environment.

## Pooled results

Each treatment has 12,094 decisions: 6,047 roots evaluated at two independently trained starts, with each root predicted only by its withheld-block model. These are **not 12,094 independent sentences**, and no official test set was opened.

| Training treatment | Correct / decisions | Accuracy | Mean cross-entropy |
|---|---:|---:|---:|
| aligned | 9,778 / 12,094 | 80.8500% | 0.421844 |
| rotated | 9,626 / 12,094 | 79.5932% | 0.460398 |
| uniform | 9,678 / 12,094 | 80.0232% | 0.538627 |

Aligned transfers the correctly paired cross-fitted lexical teacher probabilities; rotated uses the matched shuffled target control; uniform uses gold labels with uniform label smoothing. These students start from random neural weights and reuse pretrained WordPiece segmentation, not pretrained neural weights. See the original adapter for the exact target mixing rule.

## Classical baseline on the same held-out folds

The [earlier grouped lexical run](../training_grouped_lexical_v1/results/README.md)
used exactly the same fit and query hashes in all five blocks. Its plain
logistic classifier scored **82.5203% (4,990/6,047)**; its ratio-weighted
classifier scored **82.2887% (4,976/6,047)**. These each make one prediction
per root; the Transformer results above average two starts on those same roots.

The aligned Transformer average of 80.8500% is therefore **1.6702 percentage
points below the plain classical baseline**. Improvement over the uniform
Transformer control does not mean it beat the classical baseline. The separate
IMDb-trained classical model's 91.972% is a different dataset and training setup.

## Paired treatment comparisons

Intervals resample complete structural components (5,213 groups, largest 436 roots), with 20,000 draws and the original fixed seed.

| Contrast | Net correct | Difference (pp) | Component bootstrap 95% interval (pp) |
|---|---:|---:|---|
| aligned_minus_rotated | +152 | +1.2568 | [+0.7343, +1.8064] |
| aligned_minus_uniform | +100 | +0.8269 | [+0.3064, +1.3644] |
| rotated_minus_uniform | -52 | -0.4300 | [-0.8943, +0.0432] |

Original prespecified success gate: **FAIL**. It requires at least 121 net additional correct decisions against each control, positive gains for both starts and at least four blocks, and no higher mean cross-entropy against either control. This gate and its bootstrap intervals are different summaries; passing the gate does not by itself imply statistical significance.

```json
{
  "controls": {
    "rotated": {
      "both_starts": true,
      "four_blocks": true,
      "no_worse_loss": true,
      "one_point": true
    },
    "uniform": {
      "both_starts": true,
      "four_blocks": true,
      "no_worse_loss": true,
      "one_point": false
    }
  },
  "passed": false
}
```

## Every endpoint

These block-specific accuracies have different examples and should not be used as a model-selection leaderboard. No checkpoint is promoted based on this evaluation.

| Block | Seed | Treatment | Correct | Count | Accuracy | Cross-entropy |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 601 | aligned | 955 | 1210 | 78.9256% | 0.451746 |
| 0 | 601 | rotated | 937 | 1210 | 77.4380% | 0.498063 |
| 0 | 601 | uniform | 944 | 1210 | 78.0165% | 0.581442 |
| 0 | 607 | aligned | 955 | 1210 | 78.9256% | 0.444817 |
| 0 | 607 | rotated | 960 | 1210 | 79.3388% | 0.471273 |
| 0 | 607 | uniform | 947 | 1210 | 78.2645% | 0.552315 |
| 1 | 601 | aligned | 983 | 1209 | 81.3069% | 0.425030 |
| 1 | 601 | rotated | 968 | 1209 | 80.0662% | 0.460594 |
| 1 | 601 | uniform | 960 | 1209 | 79.4045% | 0.563708 |
| 1 | 607 | aligned | 996 | 1209 | 82.3821% | 0.404115 |
| 1 | 607 | rotated | 964 | 1209 | 79.7353% | 0.446388 |
| 1 | 607 | uniform | 986 | 1209 | 81.5550% | 0.509830 |
| 2 | 601 | aligned | 999 | 1210 | 82.5620% | 0.390608 |
| 2 | 601 | rotated | 977 | 1210 | 80.7438% | 0.448951 |
| 2 | 601 | uniform | 979 | 1210 | 80.9091% | 0.535558 |
| 2 | 607 | aligned | 985 | 1210 | 81.4050% | 0.400550 |
| 2 | 607 | rotated | 980 | 1210 | 80.9917% | 0.432501 |
| 2 | 607 | uniform | 987 | 1210 | 81.5702% | 0.494798 |
| 3 | 601 | aligned | 966 | 1209 | 79.9007% | 0.437490 |
| 3 | 601 | rotated | 964 | 1209 | 79.7353% | 0.459510 |
| 3 | 601 | uniform | 965 | 1209 | 79.8180% | 0.553780 |
| 3 | 607 | aligned | 983 | 1209 | 81.3069% | 0.426107 |
| 3 | 607 | rotated | 945 | 1209 | 78.1638% | 0.479271 |
| 3 | 607 | uniform | 966 | 1209 | 79.9007% | 0.536496 |
| 4 | 601 | aligned | 982 | 1209 | 81.2242% | 0.421160 |
| 4 | 601 | rotated | 972 | 1209 | 80.3970% | 0.455711 |
| 4 | 601 | uniform | 972 | 1209 | 80.3970% | 0.538186 |
| 4 | 607 | aligned | 974 | 1209 | 80.5624% | 0.416817 |
| 4 | 607 | rotated | 959 | 1209 | 79.3218% | 0.451712 |
| 4 | 607 | uniform | 972 | 1209 | 80.3970% | 0.520152 |

## Interpretation and limits

This answers the final grouped training experiment, not whether the earlier SST deployment model or the separate IMDb classifier improved. The historical IMDb 91.97% score belongs to a different classical model and dataset. The previously recommended v0.5.0 SST checkpoint is unchanged.

No teacher was refit, no gradient update was run, no hyperparameter or threshold was selected, and no official SST/IMDb/Yelp test data was fetched. The dev split was used only for the inherited exclusion preprocessing. ARM64 CPU floating-point execution may differ from the original x86 build; every archived weight and reconstructed row/split identity matched before inference.

## Evidence and reproduction

- [Protocol and commands](PROTOCOL.md)
- [Evaluation implementation](evaluate_archive.py)
- [All per-arm metrics](results/per-arm.csv)
- [Full statistics, block breakdowns and group sensitivity](results/report.json)
- [Independent calculation](results/independent.json)
- [Pre-inference all-model freeze](results/freeze.json)
- [Prediction file commitments](results/score-complete.json)
- [Runtime dependencies](results/runtime.txt)
- [Existing downloadable weights](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27)

Raw logits, token sequences and row-level answers remain in the private local evaluation directory. Published hashes bind these files without disclosing examples. The archive and historical report correctly described the endpoints as unevaluated at their cutoff; this later report supplies the missing scores.

# Pre-protocol train-state drift check

After documenting the fixed `0.01` L2-SP coefficient and the full-eligible-root design, but before publishing the protocol or running the new training, a model-state-only check compared the four previously frozen 24-update symmetric-study final weights with seed201. No sentences, model predictions, development metrics or test data were used in this check. All 9,610,754 floating-point model-state elements were included. Results are approximate:

| Prior endpoint | L2 distance from seed201 | `0.5 × 0.01 × distance²` |
|---|---:|---:|
| old-461 | 0.663566 | 0.00220160 |
| broad-461 | 0.625887 | 0.00195867 |
| old-467 | 0.651982 | 0.00212541 |
| broad-467 | 0.630674 | 0.00198875 |

The coefficient was **not changed** after this inspection. These values describe the earlier 24-update checkpoints, not the future 126-update trajectories, and cannot establish whether the chosen penalty is well scaled, useful, too strong or too weak. The planned run records the actual penalty, distance and gradient-clipping summaries. This observational check is part of the adaptive study history; no blinded preregistration is claimed.

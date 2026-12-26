# Scratch RFT: validation-only exploratory results

Frozen scratch reference: **77.41%** accuracy (675/872), **77.39%** macro-F1. The selected arm was **Pure GRPO-style, faster at 33 rollouts** with mean **77.68%** (+0.27 pp vs frozen). The packaged seed 29 checkpoint scored 77.87% (679/872) on dev. An independent reload from the safetensors bundle reproduced the exact validation record.

Across all individual checkpoints, the exploratory maximum was Pure GRPO-style, faster seed 29, rollout 33, **77.87%**. This is a post-selection dev maximum, not the primary paired comparison.

## Matched final budget: 346 updates for every seed

| Arm | Rollouts | Seed 17 | Seed 29 | Seed 43 | Mean accuracy | Mean macro-F1 | Δ frozen | Δ paired CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued CE | 43 | 77.52% | 77.52% | 77.64% | 77.56% | 77.55% | +0.15 pp | +0.00 pp |
| Pure GRPO-style | 43 | 76.95% | 76.95% | 76.95% | 76.95% | 76.94% | -0.46 pp | -0.61 pp |
| Pure GRPO-style, faster | 43 | 77.06% | 77.52% | 77.52% | 77.37% | 77.36% | -0.04 pp | -0.19 pp |
| GRPO + CE | 43 | 77.52% | 77.18% | 77.41% | 77.37% | 77.36% | -0.04 pp | -0.19 pp |

## Best shared dev milestone for each arm

| Arm | Rollouts | Seed 17 | Seed 29 | Seed 43 | Mean accuracy | Mean macro-F1 | Δ frozen | Δ paired CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued CE | 43 | 77.52% | 77.52% | 77.64% | 77.56% | 77.55% | +0.15 pp | +0.00 pp |
| Pure GRPO-style | 33 | 77.41% | 77.18% | 77.18% | 77.26% | 77.25% | -0.15 pp | -0.15 pp |
| Pure GRPO-style, faster | 33 | 77.64% | 77.87% | 77.52% | 77.68% | 77.66% | +0.27 pp | +0.27 pp |
| GRPO + CE | 43 | 77.52% | 77.18% | 77.41% | 77.37% | 77.36% | -0.04 pp | -0.19 pp |

The second table selects one shared step across three seeds for each arm and compares with CE at that same step. The logs contain the full grid and exact per-seed paired deltas. The fixed-budget table avoids different stopping points. Each dev prediction is worth about 0.115 pp within a seed; the examples and starting model are shared across seeds, and no significance or out-of-sample claim is made.

The faster pure GRPO arm led at a dev-selected intermediate step, but CE was best at the matched final budget. The faster pure arm did not beat CE at the endpoint, and the anchor did not beat CE there either. This is a small, checkpoint-sensitive signal, not a robust RL win.

## Compute and optimization diagnostics

| Arm | Mean train seconds/seed | Reward | Zero groups | KL | Entropy (nats) | Pre-clip grad norm | Pass 1 outside / active | Pass 2 outside / active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued CE | 8.79 | — | — | — | 0.0908 | 0.5258 | — / — | — / — |
| Pure GRPO-style | 10.84 | 96.73% | 88.12% | 0.01245 | 0.0754 | 0.6717 | 0.00% / 0.00% | 0.02% / 0.02% |
| Pure GRPO-style, faster | 11.49 | 97.62% | 93.69% | 0.02758 | 0.0394 | 0.4724 | 0.00% / 0.00% | 0.90% / 0.90% |
| GRPO + CE | 10.58 | 96.70% | 87.89% | 0.01186 | 0.0764 | 0.9018 | 0.00% / 0.00% | 0.02% / 0.02% |

12 completed runs, 0 training failures. **125.10 s** measured training-loop elapsed time on CPU with two PyTorch intra-op threads; **138.65 s** suite wall time through the final run (excludes downloads, setup, packaging, and focused tests). Wall-clock diagnostics are not isolated microbenchmarks. The 600 s initial training budget was not extended.

Each refinement run uses 6,920 distinct train sentences, 13,840 optimizer example visits, and 346 optimizer steps. Each RL run additionally uses 6,920 old-policy and 6,920 reference forward example visits and samples 55,360 categorical labels (reused for 110,720 action-loss evaluations). CE has no rollout/ref overhead. Over the 12 runs: 4,152 optimizer updates, 166,080 optimizer example visits, and 498,240 sampled actions across the nine RL runs.

## Verification and scope

- `pytest -q tests/test_rft.py`: **10 passed** (offline). Objective gradient direction, zero groups, both clipping signs, affine rewards, reference freeze, KL direction, deterministic sampling, exact resumed update/weight equivalence for CE and GRPO+CE, split-restricted fetch, and pairing schedule. The legacy suite was not rerun.

- Original handoff checksums matched; all original files under `reports/` are byte-identical in the reissued source ZIP. Only the scratch checkpoint was used. No dataset/cache/venv is packaged.

- The real SST **test split was not fetched, read, or evaluated**. The original study previously opened test; its results are preserved separately. No GitHub or production changes.

- See `docs/reward_design.md` for the objective and reproduction, `configs/rft-prespecified.json` for the frozen design, and `metrics.json`/`runs/*/run.json` in the weights/logs ZIP for raw results.

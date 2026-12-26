# Reward design: CPU scratch sentiment refinement

This is **classification-adapted GRPO-style contextual bandit refinement**, not token-level reasoning GRPO. Each input is a sentence, each sampled action is one of two class labels, and each action has an immediate reward of 1 if correct and 0 otherwise. There are no trajectories, generated explanations, external reward models, or paid inference calls. The rewards use the **training labels only**. On this two-action task those labels already provide full supervision, so the continued cross-entropy (CE) arm is a strong control. Sampling does not add supervision.

## Objective and numerical behavior

For an input, sample eight labels with replacement from the detached categorical old policy. Store each sampled label's old log probability. Let `A = (r - mean(r)) / (std_pop(r) + 1e-8)` within each input's group. If all eight rewards agree, set all eight advantages to exactly zero, and log the group as zero-variance. Do not discard the input: it still contributes to exact KL and, where enabled, CE. The policy loss averages over all sampled actions, including zero groups, so confidence-dependent changes in the number of usable groups do not silently alter the denominator. No divide-by-zero occurs in an all-zero-variance batch.

The loss is `-mean(min(ratio * A, clamp(ratio, 0.8, 1.2) * A)) + beta * mean(KL(current || original)) + anchor * CE`, with `ratio = exp(log p_current(action) - log p_old(action))`. KL sums exactly over both classes; the original reference is a frozen copy of the initial scratch bundle, not the periodically refreshed old policy. There is no entropy bonus. Both the old and original distributions are detached. Two optimization passes use the same stored actions and old probabilities, with intervening optimizer steps; clipping can already trigger late in pass one because the rollout spans multiple minibatches. The logs distinguish ratios outside the interval from the actions for which the clipped branch actually controls the objective. The second metric can be smaller, including when a zero advantage makes the ratio irrelevant.

The policy, rollout, and original all use eval mode (dropout off), but policy optimization still uses autograd. The attention fast path is disabled for path consistency. AdamW clips the pre-clip gradient norm at 1.0 and aborts on nonfinite losses/gradients, rather than dropping bad steps. `-1/+1` is `2r-1`; centering and standardizing cancels the offset and positive scale except for the tiny additive epsilon. Zero groups remain zero. Tested for equality to epsilon tolerance; not a separate training arm.

## Prespecified CPU comparison

`configs/rft-prespecified.json` (SHA256 `a2d3dbd25cca6896f1751ac0c31bf7569ecc291b1870805a6688ead8e9f50ba2`) was written before run outcomes. No extra tuning arms were added.

| Arm | AdamW LR | KL coefficient | CE coefficient |
|---|---:|---:|---:|
| Unchanged original | — | — | — |
| Continued CE | 0.00003 | — | 1.0 (CE only) |
| Pure GRPO-style | 0.00003 | 0.05 | 0 |
| Pure GRPO-style, faster | 0.00010 | 0.10 | 0 |
| GRPO + CE anchor | 0.00003 | 0.05 | 0.5 |

The faster arm changes both LR and KL, so its comparison does not isolate either variable. The anchored arm changes only the CE term relative to the same-LR pure arm. Each of seeds 17/29/43 starts from the **same** 1,295,874-parameter `scratch-a-s17` checkpoint and tokenizer; the seeds govern follow-up example order and, for RL arms, independent action RNG. They are not independent initial models or independent data splits. The original parameters, vocab, and architecture metadata must match three pinned SHA256 digests before loading.

One seeded, length-bucketed traversal of the 6,920 train sentences yields 173 minibatches of 40 and is divided into groups of four minibatches (five for the last rollout). The two passes yield identical minibatch ordering and 346 optimizer updates, 6,920 distinct sentence inputs, and 13,840 optimizer example visits per arm and seed. No remainder is dropped. CE replays the same minibatches as RL on both passes; it does not pay for a frozen-reference or old-policy forward. Each RL run adds one old-policy and one reference forward per distinct sentence (13,840 extra forward example visits) and draws 55,360 labels, but those labels reuse one two-logit vector per input, not eight forward passes. Anchoring uses the current logits already computed. All adaptive arms use the same dev cadence (rollouts 11/22/33/43; steps 88/176/264/346). `run.json` logs individual optimizer steps; aggregate rollout reward/zero-group figures count each rollout minibatch once.

Dev accuracy on the same 872 examples selects the arm and **one shared milestone** across three seeds using mean accuracy, then mean macro-F1, then earlier milestone, then arm declaration order. Within the selected arm and milestone, accuracy then macro-F1 then smaller seed selects the inference bundle. This protocol reports both shared milestones and the terminal fixed-budget comparison, plus an explicitly exploratory maximum over individual runs. A positive dev difference is not proof of generalization, and individual maxima must not be substituted for the paired comparison. The packaged inference bundle criterion is a strict improvement in the selected arm's mean over frozen scratch dev. The original study had already evaluated its test split; this extension neither fetches nor reads nor evaluates real SST test data. It is not a new holdout result. There is no new pretrained arm.

## Reproduce

Dependencies for this refinement on Python 3.9: CPU `torch==2.5.1+cpu`, `safetensors==0.5.3`, `numpy==2.0.2`, `scikit-learn==1.6.1`, and `pytest==8.3.5` for focused tests. The original requirements list also includes the legacy pretrained-path dependencies, not needed here. The data source is the [original study's hash-pinned Harvard mirror](https://github.com/harvardnlp/sent-conv-torch/tree/d61ded09c99c0199d8c5bca946cd65864de2b296/data) and the original model is from the authorized initial source/weights handoff. Place the unpacked `cpu-sentiment-scratch-a-s17` bundle in a local directory without editing it; the CLI checks all three input digests. The follow-up code is `src/cpu_sentiment/rft.py` and `src/cpu_sentiment/rft_objective.py`.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
python -m pip install 'safetensors==0.5.3' 'numpy==2.0.2' 'scikit-learn==1.6.1' 'pytest==8.3.5'
export PYTHONPATH=src
python -m pytest -q tests/test_rft.py
python -m cpu_sentiment.rft fetch --data ./rft-data
python -m cpu_sentiment.rft suite --config configs/rft-prespecified.json --data ./rft-data \
  --original /path/to/cpu-sentiment-scratch-a-s17 --out ./rft-suite
```

Use `run` instead of `suite` with `--method grpo --seed 17` and an empty `--out` to reproduce one run. Optionally pause at a milestone with `--stop-after-rollouts 11`, then repeat that run with `--resume` and without the stop flag. `resume.pt` is local state only and loaded with `weights_only=True`; the checkpoint stores optimizer state and exact rollout progress. The schedule and action streams are regenerated deterministically from seed and rollout index. Milestone inference bundles use non-pickle safetensors. The released weights/logs archive does not contain optimizer resumes, the original weights, or unused intermediate bundles. `reports/rft/RESULTS.md` is the human-readable report; the weights/logs archive includes full histories, metrics, config, provenance, and console logs.

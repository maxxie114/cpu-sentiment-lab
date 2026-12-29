# Joint sentence/review adaptation: SFT versus SFT + DPO

Frozen before training, December 29, 2026 UTC. User objective: one model with arithmetic mean accuracy >=85% across official IMDb and binary SST test sets, weighting datasets equally. Both tests are reused research benchmarks. This is an exploratory continuation, not fresh independent confirmation.

## Rationale

The current 2.30M-parameter full-review Transformer scores 88.144% IMDb and 74.5195% SST, mean 81.3317%. Its training inputs were IMDb reviews. We will introduce genuine SST sentence/phrase supervision while retaining IMDb replay, using one shared model and head without dataset IDs or routing. Joint exposure addresses the observed domain mismatch; a matched DPO arm tests an objective change independently.

Earlier GRPO experiments failed to beat continued cross-entropy at the matched endpoint: CE 77.56% SST dev versus 76.95% pure GRPO and 77.37% GRPO+CE; the faster GRPO arm had 93.69% zero-variance reward groups. [Prior results](../../reports/rft/RESULTS.md). This motivates a direct supervised control and an unsampled preference objective, not a claim that DPO must win.

DPO reference: [Rafailov et al.](https://arxiv.org/abs/2305.18290). Here preferences are correct-vs-incorrect class labels derived from gold training labels, not human response rankings, new knowledge, or generative reasoning. This is a binary-classifier adaptation of DPO.

## Fixed arms and resources

Both arms start from the existing distilled epoch-6 checkpoint, SHA-256 `508c85d4035f8c98458638aa6e73f91bf9e9e20d8efce30582c60951b0aa73a6`. Same architecture, vocabulary, all-token input handling, random seed, example schedule, optimizer, and 4,000 updates per arm. No new pretrained neural weights or paid API calls. Local Jetson GPU only, two CPU threads, 30% CUDA allocation ceiling, two-hour run ceiling. All epochs and failed runs retained.

- **joint_sft:** domain-balanced binary cross-entropy on SST gold roots/phrases and IMDb gold/soft-pseudo replay.
- **joint_sft_dpo:** identical objective plus a 0.25-weighted preference loss on gold examples only, relative to the frozen starting checkpoint.

For scalar positive logit z, frozen reference logit z_ref and binary gold y, the exact two-class DPO loss is `softplus(-beta * (2*y-1) * (z-z_ref))`, beta=0.5. Correct label is preferred and its opposite rejected. No sampled actions, reward model, PPO loop, or test-derived preferences. The CE term remains present; DPO is an auxiliary ablation, not standalone DPO. Soft pseudo-labels receive no DPO preference.

## Data and updates

Pinned SST training roots plus pinned GLUE SST-2 training phrases, merged with the existing conflict/dedup rules. Exclude normalized exact matches to official SST development/test texts and IMDb validation/test texts; test text used only for contamination screening, never its labels. Full official SST development (872 rows) and original filtered IMDb development (3,078 rows) are validation only. No training on the earlier 6,047 comparison corpus as a separate resource: it is part of SST training, so it is no longer an evaluation endpoint.

Retain existing IMDb gold training corpus and first 8,192 soft pseudo reviews in the previously frozen hash ordering. No new synthetic data, teacher queries, pseudo-label thresholds or confidence-based selection. Exclude any IMDb replay exact text overlap with SST dev/test. The original starting model's historical data exposure is disclosed, not erased by these exclusions; approximate semantic overlap is not ruled out.

Per logical update: 16 SST roots, 16 SST phrases, 8 IMDb gold reviews, 8 IMDb soft-pseudo reviews. Each pool cycles through seeded permutations, sampling without replacement until exhausted. Average SST CE and IMDb CE with 50% weight each. DPO also uses 50% SST / 50% IMDb gold weighting. Split logical batches at 64 chunks for gradient accumulation; no input truncation. Same draws in both arms; dropout seeded by update. AdamW peak LR 0.0003, 5% warmup then cosine decay to 10% peak, weight decay .01, gradient clipping 1.0. Eight fixed blocks of 500 updates, not eight passes over all examples.

## Selection and final evaluation

Evaluate both validation sets at baseline and after each block, using float32. Include the unchanged parent as an eligible safety endpoint. Select exactly one endpoint across both arms using highest `(IMDb dev accuracy + SST dev accuracy)/2`, then higher worst-domain accuracy, lower mean validation log loss, earlier epoch, and plain SFT on remaining ties. Do not select using test accuracy. Record all individual domain scores to expose trade-offs.

After nomination is written and hashed, evaluate that single frozen endpoint on all 25,000 official IMDb test reviews and 1,821 official SST binary test sentences. Report counts, individual accuracies, unweighted dataset mean, changes from parent, and whether 85% was attained. Baseline test predictions already exist and will be reused. Save raw predictions, independently recount, and publish code, weights, protocol and results. No threshold tuning, endpoint changes or extra rounds based on final tests; missing the target is a valid result.

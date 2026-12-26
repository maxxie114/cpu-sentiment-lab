# From-random SST Transformer: replacement-detection pretraining ablation

**Question.** Does learning to detect corrupted words in unlabeled movie sentences improve a fresh standalone Transformer on binary SST, relative to the same fresh architecture trained directly with the same supervised/teacher objective? This is a development-only follow-on to the completed v0.6.0 cycle, built on merged PR #12 (`902282f9f1fa9fbfcf6eca25c97c7629fb1bd4c1`). The run started from PR #12 before PR #13 was merged. The deliverable is based on merged PR #13 (`76de68dad62fada3018a7b392773b9955956966c`), preserving its existing confidence report, source, historical reports, and releases.

## Protocol before pretext outcomes

- Architecture: width 192, 3 self-attention blocks, 4 heads. Both Transformer initializations are exact deterministic random draws (seed 51591), with the same pinned DistilBERT-derived WordPiece vocabulary and 64-token maximum. No pretrained weight is used. A same randomly initialized classifier is preserved unchanged through pretraining and trained only downstream. Teacher supervision below is previously cached only, not copied parameters or a live API.
- One deterministic snippet per deduplicated review from the official pinned IMDb unsupervised train shard (no IMDb test). One class-free split: 36,000 train and 1,024 internal pretext rows, chosen before scoring. Exclude exact normalized overlapping known SST train, internal and development sentences; substring and public pretraining overlap remain possible. No IMDb or Yelp external evaluation is repeated.
- Replaced-token objective: attempt replacement independently at 18%, using empirical training token frequency buckets and the WordPiece continuation flag. A fixed per-token candidate table constrains alternatives. If the sampled replacement equals the input, count it as unchanged. Pad/special tokens are not replaced; active special tokens remain unchanged negatives. A learned one-output detector receives binary token targets, with positive and negative losses averaged separately. It is discarded before downstream training. Balanced accuracy on the fixed corrupted 1,024-row pretext internal set measures only this synthetic objective, not sentiment. This lightweight corruption differs from generator-driven ELECTRA ([Clark et al.](https://arxiv.org/abs/2003.10555)).
- Downstream same examples, batch order within phase, warm-up/cosine schedule, loss weights, teacher supervision, and number of updates. Compare the pretrained encoder to the exact randomly initialized counterpart, four expanded and three SST-root epochs in each arm. Use the existing verified train-only teacher logits; model selection by the previously established internal SST check over all epochs, and original SST dev for reporting. The pretext arm necessarily gets extra unsupervised data and compute; no claim of equal total compute.
- Checkpoints every 48 batches without changing the seed/order on resume. Record pretext/arm runtime, exact word-token corruption rates and standalone safetensors. No original SST test, IMDb test or Yelp data appear in training or checks. The original SST dev is repeatedly used: do not infer an independently measured gain from it. If this does not improve the incumbent's dev score, retain the incumbent and report the outcome.

## Reproducible development-only invocation

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m cpu_sentiment.research_pretext \
  --sst-data /path/to/sst-train-and-dev-only \
  --imdb-unsupervised /path/to/pinned-imdb-unsupervised-directory \
  --prior-run /path/to/verified-v0.5-run-with-train-cache \
  --teacher /path/to/pinned-tokenizer-directory \
  --out /path/to/pretext-run
```

For a resume use the same output and exact code/config/data. The locked directory may contain raw token features and local PyTorch resume state; do not publish them. Publish only aggregations and Safetensors model weights plus the tokenizer and its license. No paid inference, GPU, or outside task execution is involved.

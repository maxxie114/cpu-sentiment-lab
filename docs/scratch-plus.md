# Supervised scratch upgrade: reproduction and scope

This is a separate experiment from the original and RFT studies. Do not regenerate their reports, replace their weights, or treat the original test as fresh. The CPU experiment begins with randomly initialized token/position embeddings, attention, feed-forward blocks and head. No outputs or weights from BERT or the old scratch runs enter this study. The released old bundles are exercised for **offline compatibility only**.

## Commands

```sh
python -m pip install -r requirements.txt
python -m pip install -r requirements-scratch-plus.txt
export PYTHONPATH=src
python -m cpu_sentiment.scratch_plus prepare --data ../scratch-data --out ../scratch-run
python -m cpu_sentiment.scratch_plus study --data ../scratch-data --out ../scratch-run
# Derive and inspect freeze.json and its SHA-256 before test access.
# Optional one-shot, previously used benchmark (not a fresh test):
python -m cpu_sentiment.scratch_plus secondary --data ../scratch-data --out ../scratch-run
python -m cpu_sentiment.cli --threads 2 chat --model /path/to/unpacked/model --text 'I liked the acting.'
python -m pytest -q
```

Use the same working directory for `study` and `secondary` when passing relative paths. The configured budget is per invocation. `study --resume` resumes at the last saved epoch given an unchanged code/config lock and unfrozen output directory; interrupted epochs replay from the start. Local `resume.pt` contains training state and is not distributed; only load locally produced resume files. A hard interruption during the multi-file epoch write can leave an inconsistent best bundle and epoch state; if suspected, rerun in a clean output directory. The single-shot secondary marker is written before any test access and does not silently retry on failure. The test split is not needed for the train/dev study or offline tests.

## Study design

- Existing implementation: [`src/cpu_sentiment/model.py`](../src/cpu_sentiment/model.py), original run history in [`reports/experiments.json`](../reports/experiments.json), RFT in [`reports/rft/RESULTS.md`](../reports/rft/RESULTS.md). Only two original LR/dropout candidates; extra seeds were for the favored recipe. Historical comparison is descriptive rather than a fresh paired rerun.
- Prespecified configuration: [`configs/scratch-plus.json`](../configs/scratch-plus.json). A 2-layer, 4-head, width-96 pre-norm Transformer with masked mean+max pooling of contextual token vectors, low-variance random trainable embeddings and positions, gradient clipping, AdamW, 0.20 dropout, 0.04 label smoothing, warmup/cosine, and dev checkpointing. No ensemble. Dynamic padding with length buckets reduces CPU cost without keeping an ordered length curriculum.
- `roots`: 6,911 normalized, deduplicated full training sentences. Independent of phrase labels. `expanded`: union with the official GLUE SST-2 training shard, grouped by normalized text and deduplicated, dropping cross-label groups and letting original roots win equal-label duplicates. No dev labels select targets. After expanded training, start a short full-sentence consolidation from the best expanded checkpoint with a fresh optimizer and lower LR; for selection, include both pre- and post-consolidation bests. This is supervised training from scratch with **additional labels**, not an architecture-only gain. The same architecture/tokenizer capacity is used for both arms, but vocabulary contents, example count, number of updates, stage schedule and compute differ. No claim of a single-knob causal ablation.
- The 48-token cap follows the original sentence train P99 of 47. With cap 48, 50/6,920 original train rows and 2/872 dev rows truncate. The vocabulary cap rises from 8,000 to 12,000 with the narrower embedding width, retaining more of the 13,842 original train types while staying at about 1.3M parameters. Vocab is always fitted to that arm's train rows, never dev or test.
- Dev screening uses accuracy, then macro-F1. The chosen recipe is run at seeds 17/29/43; the packaged checkpoint is the median dev-ranked seed (not the max). Both screening and per-seed checkpointing reuse dev. Seed SD describes run variability, not independent benchmark uncertainty. The optional test reports a descriptive Wilson interval, not a paired significance test.
- The train accuracy/loss series is the online training-batch metric, with dropout enabled; dev metrics are model eval at epoch end. Smoothed train cross-entropy and unsmoothed dev cross-entropy are not the same objective. OOV/length breakdown counts are descriptive, using truncated input.

## Sources and limitations

- [Public baseline revision](https://github.com/maxxie114/sentiment-transformer-experiment/tree/3ed2cad), [historic held-out report](https://github.com/maxxie114/sentiment-transformer-experiment/blob/3ed2cad/reports/RESULTS.md) and [v0.1.0 release bundles](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.1.0).
- [Original Stanford SST](https://nlp.stanford.edu/sentiment/), [pinned original-sentence mirror](https://github.com/harvardnlp/sent-conv-torch/tree/d61ded09c99c0199d8c5bca946cd65864de2b296/data), and [pinned StanfordNLP SST-2 dataset card](https://huggingface.co/datasets/stanfordnlp/sst2/blob/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/README.md). We use the latter's **train parquet only**, not global phrase files or the GLUE dev/test parquet. The shard mixes fragments and full sentences; it does not expose parent-tree IDs. Split provenance is inherited from the published train shard; exact normalized dev text overlap checks do not establish absence of near-duplicates, dev substrings, or shared ancestry. The original study found two train–test duplicate groups; the secondary benchmark retains the original splits. We do not estimate new expanded-train/test overlap or clean the secondary test post hoc.
- [Google BERT-Tiny source](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) and [compact BERT paper](https://arxiv.org/abs/1908.08962). Its prior result uses an upstream language-trained encoder (plus a newly initialized classifier), versus newly random parameters here. Upstream data, compute, tokenization, and parameter count differ, so near-equal benchmark scores would not imply equal training efficiency or equivalent capabilities.
- The HF dataset card marks the license as `unknown`. The corpus is not included or relicensed in the handoff. Check dataset and underlying review terms before redistribution or production use. The project's code license does not license the corpus.

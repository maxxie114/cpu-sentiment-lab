# Final research archive — December 27, 2026

> Historical document. See [the December 29 final conclusion](FINAL_RESULTS.md) for the accepted dual-dataset model and subsequent local experiments. Original results below are preserved.

Research was stopped at the owner's request. No further training or evaluation was performed for this archive.

## Latest completed run

All 25 lexical teachers and 30 randomly initialized Transformers completed: five fixed grouped training blocks, two seeds (601 and 607), three treatments, 1,104 updates per student and 33,120 total updates. The run stopped before joint freeze or scoring. **Accuracy is unknown.** All 30 terminal weights are archived; none was selected as a winner. Sixteen private recovery round trips completed before cancellation; the later weights-only export independently matched all 30 original tensor identities.

[Download the archival release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27). The release is a prerelease archive and is not marked latest. It contains:

- `sst-pr77-30-UNEVALUATED-weights.zip`: 30 FP32 Safetensors checkpoints, vocabulary, architecture and tokenizer configurations, per-model manifest and checksums (127,879,559 bytes).
- `sst-pr77-source-and-execution-archive.zip`: matching `model_definition.py`, export script, frozen dependencies, production wrappers, aggregate logs and artifact inventories.
- `SHA256SUMS.txt`: checksums for both downloadable archives.

Use the companion source's `Student` class with the weights archive's `config.json` → `arch` and strict state loading. These are not Hugging Face AutoModel bundles. Each model excludes its own held-out training block; the archive is not an ensemble or a production recommendation. No optimizer, raw corpus, labels or individual predictions are in the new weights asset.

## Code and earlier results

[Final source and execution snapshot](../experiments/training_grouped_student_archive_v1/README.md) · [Full execution adapter](../experiments/training_grouped_student_adapter_v1/README.md) · [Historical scripts recovered by the archive audit](../archive/historical-source/README.md).

All retained public source archives were audited by Python-file content against tracked files and Git history; seven missing historical scripts were recovered. The final production handoff adds run-specific scripts and records missing from PR77. Original snapshots and their checksums remain unchanged. Historical wrappers are provenance, not automatic launch instructions.

Existing releases remain available: [v0.5.0 recommended SST Transformer](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.5.0) and [v0.6.0 research models](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.6.0), alongside v0.1.0–v0.4.0. The 82.76% SST score used a previously used test set. The 91.97% IMDb classical result is a different dataset and model class. Neither supplies an accuracy estimate for the final 30 models.

The [checkpoint catalog](../experiments/training_grouped_student_archive_v1/checkpoint-bundles.csv) includes overlapping historical bundles and private recovery inventories. It is not a claim that all historical checkpoints were published or revalidated. Earlier private optimizer/recovery bundles remain private; existing public release assets and the final 30 weights are downloadable. No confidential storage identifiers or temporary signed links are included.

## Verification performed during archival delivery

- Source archive: 109 members, 108 payload hashes, exact inventory and CRC.
- Weights archive: 36 members, 35 payload hashes, exact inventory and CRC.
- All 30 original model identities recomputed from Safetensors bytes; 35 FP32 tensors and 1,062,786 parameters per model; complete 5 × 2 × 3 grid.
- No model inference, evaluation, optimizer step or research continuation.

Source licensing and dataset/tokenizer provenance remain subject to the existing model and data cards; this archive does not expand upstream rights.

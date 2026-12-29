# Model card: two CPU Transformer classifiers

> Historical document. See [the December 29 final conclusion](FINAL_RESULTS.md) for the accepted dual-dataset model and subsequent local experiments. Original results below are preserved.

**Intended use:** reproducible, small-model research and an offline demo for English film-review sentiment. Input is one string, output is a forced binary label and an uncalibrated winning softmax score. No intermediate neutral class and no text generation. Not appropriate for decisions about people, moderation, high-stakes routing, confidence-based automation, production SLAs, or multilingual interpretation.

**Training provenance:** The scratch model learns the vocabulary, positional embeddings and all encoder/classifier weights from the SST training split in this environment. The BERT classifier starts from [Google's general-language `bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) at revision `30b0a37ccaaa32f332884b96992754e246e48c5f`; the pretrained BERT encoder and pooler were loaded and the binary classifier initialized locally. Its original language pretraining is upstream work and is not part of the CPU experiment. This source is not a sentiment checkpoint. The experiment logs record missing and unused upstream keys. Both BERT encoder and classifier weights were updated here. Exact pinned source hashes are in `reports/pretrained-sha256.txt`.

**Measured performance:** see `reports/RESULTS.md` and `reports/metrics.json`. Scores are on full-sentence Stanford movie reviews. The Wilson interval is a binomial interval for overall accuracy on this sample, not an interval across different seeds or domains; correlated examples can make it overconfident. The seed study is reported on validation only. Validation-selected scores can be optimistic. CPU latency is measured on authored probes, batch one, including tokenization and warm-up excluded; it is not a benchmark on other hardware.

**Failure modes:** mixed praise and criticism, sarcasm, negation/contrast, uncommon words, long documents whose important clause is truncated, and domain or language shift. A factual sentence still receives a polarity. See synthetic probes and ID-only held-out errors in the results. Examples illustrate behavior, not generalization guarantees.

**Distribution:** authored code is MIT. The upstream Google BERT checkpoint and vocabulary are Apache-2.0; the fine-tuned bundle preserves upstream attribution and license. The SST data is not distributed, and no blanket license is asserted for any rights SST-derived weights may require. Do not treat the scratch bundle or weight modifications as covered by the source code's MIT grant. Dependencies retain their own terms. The chat bundle is loaded from local safetensors/JSON; do not load foreign optimizer snapshots.

## KD study extension

See the separate [randomly initialized KD student and matched CE model card](kd/MODEL_CARD.md). No teacher weights or vocabulary are copied into the student; the KD arm learns pretrained SST-2 knowledge through teacher logits during expanded training, so it is not a no-pretraining baseline.

# Experiment protocol

## Goal
Build an educational public portfolio project that demonstrates real CPU training, reproducible evaluation, and an interactive binary sentiment classifier. Optimize validation accuracy subject to measured CPU cost and small model size; do not claim globally optimal accuracy.

## Candidate models
- TF-IDF plus a linear classifier: fast reference baseline.
- Transformer encoder trained from scratch: initially about 1–3M parameters, learned token/position embeddings, masked pooling, binary classification head.
- Fine-tuned general-language BERT-Tiny: `google/bert_uncased_L-2_H-128_A-2`, approximately 4.43M parameters. Its earlier pretraining is outside this project's CPU experiment. No sentiment-fine-tuned checkpoint may be passed off as our training.

100M parameters is a ceiling, not a target. Benchmark hardware and batch throughput before increasing size. CPU only; no purchased GPU or inference API calls.

## Data and evaluation
Prefer original Stanford Sentiment Treebank full-sentence binary splits, excluding neutral root labels. Preserve original sentence-level train/dev/test membership. Do not create validation by randomly splitting overlapping SST phrase examples. Record dataset source, terms, hashes, exact preprocessing thresholds and duplicate handling. Do not redistribute raw data with the source code.

Fit vocabulary/vectorizers only on training data. Tune learning rate, dropout and epoch count using development data, log all attempted configurations, and freeze the selected Transformer before final held-out evaluation. Never tune against the final test set or select seeds based on test scores.

Report accuracy, macro F1, confusion matrix, an accuracy confidence interval, parameter count, training wall time, CPU inference latency and hardware. Record all seeds and failed trials. Scores in the demo must not be described as calibrated probabilities unless calibration is separately validated.

## Execution and acceptance
Hyperagent implements and trains; Codex reviews and publishes. Initial actual training budget: approximately 30 minutes wall time, adjustable after measured throughput. Checkpoint long runs and preserve logs. A successful deliverable includes real trained weights, runnable source, CLI demo, meaningful offline tests, model/data cards, and exact reproduction commands. Any incomplete experiment or unavailable dependency must be disclosed.

## Provenance and scope
Personal repository: `maxxie114/sentiment-transformer-experiment`. No company repositories or production systems are part of this work. No private chat logs, credentials, or production data may be published. Author-written code will use MIT; upstream datasets and pretrained model licenses remain separate.

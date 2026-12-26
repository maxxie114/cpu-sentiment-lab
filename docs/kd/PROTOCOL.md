# CPU knowledge distillation: methods and reproduction

## What is being tested

Does a pretrained sentiment teacher improve a **randomly initialized** 1.307M-parameter `ScratchPlusEncoder` over the same student trained with cross-entropy (CE)? No upstream weights, tokenizer vocabulary, or representations are copied into the student. The KD student nevertheless learns from **pretrained knowledge** through teacher scores. This is not a no-pretraining result.

The teacher is [`distilbert/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13), an already pretrained DistilBERT fine-tuned upstream on SST-2. The upstream card reports ~91.3% dev accuracy; we measure it again on the exact 872-row original dev mirror. This is a deliberate task-specific teacher choice, not a blind comparison among teacher candidates. The upstream use of SST-2 and its benchmark makes dev performance non-independent of upstream model development. Teacher training costs and upstream exposure are not included in this CPU budget.

## Data and treatment

- The exact existing preprocessing combines original train roots and the pinned official GLUE SST-2 **train** parquet; it excludes exact normalized dev overlap, drops contradictory groups and retains one row per remaining normalized-text group (root first). Expected expanded size: 67,079; consolidation roots: 6,911. Original dev texts are used by the existing exclusion rule, never as teacher training targets. Vocabulary fits only on selected expanded training rows. See [data card](../DATA_CARD.md), [original scratch-plus procedure](../scratch-plus.md) and [SST paper](https://aclanthology.org/D13-1170/).
- Verify all teacher assets with pinned SHA-256, load **only safetensors** locally with `trust_remote_code=False`, verify both class maps (0 negative, 1 positive), freeze teacher params, and run `eval()` plus `inference_mode()` on CPU. Teacher: own fast WordPiece tokenizer, max length 128, stable length buckets with right dynamic padding. Student: local scratch tokenizer, max length 48, masked mean/max pooling. Row identity includes split-qualified IDs, raw text hashes, ground-truth labels, teacher revision/assets, logical class order and tokenizer specification/hash. Atomic hash-checked cache shards store raw logits in original row order. No dev or test logits enter the training cache. The timing warmup and probe are uncached, and only the scored training shards become training targets.
- In the 5 expanded epochs use `(1-alpha) * CE(y, student) + alpha * T² * KL(teacher_T || student_T)` with batchmean KL, computed from student log-softmax and detached teacher softmax. The hard-label term uses the existing 0.04 smoothing. Both arms then start from their best expanded dev checkpoint and do **4 CE-only root consolidation epochs**. This keeps every consolidation input independently train-only and isolates teacher use to the expanded phase. Both arms get all nine checkpoint opportunities even when dev drops. AdamW, batch size, seeds, learning-rate schedule, smoothing, architecture, gradient clipping and update counts are matched. Training ordering and dropout seeding are shared within each seed.
- Seed 17 pilots: CE and five KD settings (alpha, T): (.25, 2), (.50, 2), (.75, 2), (.50, 4), (.75, 4). Choose KD by dev accuracy then macro-F1, ties by listed config order. Replicate both chosen KD and CE at seeds 29 and 43. In each run, select across both phases by dev accuracy then macro-F1, earlier checkpoint on exact ties. Select the median of each arm's three checkpoints by dev accuracy, macro-F1, then ascending seed. Same dev selects epochs and recipe; do not read dev deltas as independent generalization evidence.
- Lock configuration and source before scoring the training cache and before all dev results. Budget sizing uses only the 256-row length-stratified teacher timing probe and 24 synthetic-logit student update timings, with 20% teacher and 15% student projection margins and a 14% budget reserve. If full training will not fit, pick the largest projected feasible multiple of 1,000 (minimum 5,000), ranking train row IDs by a fixed salted hash and restoring original order. Both arms use the same rows, epochs and budgets either way. The discardable student timing model is not reused. Root consolidation continues to use the same fixed train-root pool.
- Freeze selected recipes, seeds, code, config, reports and model/vocab hashes before the optional test command. An exclusive marker records the single permitted opening of the previously used 1,821-row original test. Score the frozen KD, CE and teacher in one pass. Report paired row bootstrap percentile intervals (20,000 fixed-seed draws) with the counts of rows only one arm got right. These intervals condition on the selected checkpoints and treat rows as independent; they do not cover model selection, seed variation or duplicate dependence.

## Reproduce

From the repo root on Linux, with two CPU threads or fewer and approximately 4 GiB of RAM:

```sh
python -m pip install -r requirements.txt -r requirements-scratch-plus.txt
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
args='--data lab-work/kd-data --teacher lab-work/kd-teacher --out lab-work/kd-run'
python -m cpu_sentiment.kd prepare $args       # train, original dev and pinned teacher only
python -m cpu_sentiment.kd cache $args         # probe, lock, cache train logits, measure teacher dev
python -m cpu_sentiment.kd train $args         # train all prespecified attempts and freeze
sha256sum lab-work/kd-run/freeze.json
# Optional previously used benchmark; not a new held-out result. Run only once per frozen study.
python -m cpu_sentiment.kd secondary $args
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

`resume-cache` reuses verified completed shards after a handled interruption that recorded spent compute. An unaccounted hard interruption is refused rather than silently resetting the budget; use a new independently budgeted output directory if needed. Complete chunks are not rescored on resume; a partly completed chunk can be replayed. The teacher assets, logits and ordered ID/hash binding are retained locally, not distributed. Hashes, per-chunk timing and public input pins are in the release reports. Because full-size was chosen on this CPU, run on comparably fast hardware to reproduce that allocation within 45 minutes. Reruns are subject to platform/library numerical differences.

The original test still contains two previously documented original train–test duplicate groups. Retaining original rows ensures comparability, not independence. No new test overlap audit or cleaning was used. The GLUE phrase shard has no parent-tree IDs; this audit cannot rule out near-duplicates, shared sentence trees, or upstream pretraining/fine-tuning exposure. Teacher and student may share errors and dataset biases. The teacher's larger model and upstream training are not matched to the student, so its score is a reference rather than part of the causal KD/CE contrast. See [model and distribution notes](MODEL_CARD.md).

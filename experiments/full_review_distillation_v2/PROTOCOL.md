# Full-review classical-teacher distillation, v2

## Explicit amendment after the stalled v1 run

V1 was stopped after four epochs per arm, at 48.73–51.27% validation accuracy.
No official test evaluation was run. Its code, histories and checkpoints are preserved.
A training-only 2,048-review diagnostic held everything fixed except positional
signal scaling: scale 1.0 stayed at 50.0% training accuracy after four passes;
scale 0.05 reached 93.1641%. These are memorization/optimization diagnostics, not
held-out results. Initial positional RMS was 29.5 times lexical projection RMS.

V2 changes only the positional amplitude to 0.05 at chunk and review levels.
Restart both arms from the same random seed; reuse the exact frozen dataset, teacher
targets, splits, six-epoch schedule and optimizer settings. This is an explicitly
adaptive amendment, not an untouched preregistered experiment. No extra pseudo labels,
paid API calls, validation-based parameter sweep or official test access is involved.


User authorized new training on December 28, 2026 and explicitly permitted the
local Jetson GPU. No Jev, Hyperagent or other paid API calls. No infrastructure
purchases. This is a new experiment; earlier archives and results are preserved.

## Teacher and corpus

Reuse the checksum-verified v0.6.0 `word-nbneg-c8` classical model (historical
IMDb official score 22,993/25,000). No teacher refitting. Reproduce its original
2881/3098 development count before accepting soft targets. Use the pinned IMDb
training and 50,000-row unlabeled shards. Keep only deduplicated eligible reviews;
do not inflate the count to reach 50,000. Archive actual exclusions and counts.

Keep the original grouped training/development split. Remove normalized exact
and approximate near overlaps against test text, then dev, then fit, and deduplicate
the pool. The approximate filter uses bottom-64 5-word-shingle sketches, candidate
matches on eight minimum buckets and sketch Jaccard >=0.90. It cannot guarantee
removal of every paraphrase. Read test TEXT ONLY for exclusion at preparation;
do not read test labels or run test predictions during training.

Human gold labels remain ground truth on fit examples. Save sigmoid teacher
margins as soft targets for every retained unlabeled review, including uncertain
ones. Hash-sort the pool before training; no confidence-based cherry-picking.

## Student and input

Random neural weights; inherited uncased BERT WordPiece segmentation only.
2,296,129 parameters: 64-dimensional token embeddings, projected to width 96;
two four-head chunk Transformer layers; one four-head review Transformer layer.
Every content token is retained in 126-token chunks with two special tokens.
Combine chunk representations, encode chunk order, then pool over the whole review.
There is no truncation to the first sentence or 62 tokens and no pretrained neural
parameter, lexical-feature skip connection or teacher feature at inference.

The GPU benchmark selects the fastest of 16/32/64 chunks with peak allocated
memory under 1.2 GB. The admitted run uses CUDA on Orin, bfloat16 training, float32
validation/test inference, two CPU threads, and a 30% CUDA memory allocator cap.
The synthetic benchmark is not a sentiment result or end-to-end runtime promise.

## Matched progressive experiment

Two arms start from identical random weights (seed 20261229):

1. `gold_replay`: human-labeled fit reviews plus repeated fit reviews.
2. `distilled`: the same human-labeled fit reviews plus newly teacher-labeled reviews.

Two epochs with 5,000 new reviews, two with 20,000, then two with the full retained
pool. This is a **progressive curriculum**, not three independent sample-size
experiments; later phases include both more data and more training. Compare arms
within each phase using the same number of slots, minibatches and optimizer updates.
Replay reviews match teacher-positive/negative class and chunk count when possible;
otherwise use the closest available chunk count and report the mismatch count.

Gold slots weight 1.0; added slots weight 0.5 in BOTH arms. Distilled added slots
use soft probabilities; replay slots use true gold labels. Each epoch covers all
fit slots once and the current added slots once. Match batch plans using the larger
chunk cost of the two corresponding inputs; this is not exactly equal FLOPs.

AdamW, peak LR 0.0015, 5% update warmup, cosine decay to 10%, weight decay .01,
dropout .10, gradient norm cap 1.0. No hyperparameter sweep. Save resumable states
every 100 updates and all epoch endpoints. Validate after each epoch. Choose each
arm's highest validation accuracy, then lowest validation loss, then earliest epoch.
Freeze both nominees before official test inference. Never select using test results.

A 12-hour wall ceiling saves progress and stops rather than silently extending.
OOM or nonfinite values stop for investigation; no silent review dropping or truncation.

## Final evaluation and limitations

Evaluate the two frozen nominees and the fixed teacher once on all 25,000 official
IMDb test reviews. Report a secondary slice excluding exact original training-set
matches, teacher reproduction, accuracy, loss, confusion matrices, and paired
2,000-draw bootstrap intervals over exact normalized review groups. Preserve all
outcomes, including failure to reach 90% or to beat the teacher/control.

The teacher and original model-selection process already encountered some duplicate
reviews. Filtering the new student dataset cannot undo the teacher's history.
IMDb's test has already been used elsewhere in this project: this is a reused
benchmark, not fresh independent confirmation. One seed and a fixed curriculum
cannot establish broad statistical reliability across retraining.

Full text, token arrays, row targets, resume states and evaluation predictions stay
in the private local archive. Publish source, protocol, data/compute audits, all
learning curves, aggregate evaluation, and downloadable student weights.
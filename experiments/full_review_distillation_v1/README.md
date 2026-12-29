# Full-review distillation from the archived classical teacher

New experiment authorized December 28, 2026. **Stopped after four epochs per arm: optimization stayed near chance.**

- Teacher: archived `word-nbneg-c8`, 91.972% historical IMDb official score.
- New pseudo-label dataset: **48,870** deduplicated IMDb reviews from a 50,000-row
  pool, preserving teacher probabilities; no paid model calls or generated text.
- Gold fit: **21,694** reviews; validation: **3,078** reviews after exclusion screening.
- Student: **2,296,129** random-weight hierarchical Transformer parameters.
  It processes every review token in chunks and combines all chunks.
- Two matched arms: gold replay control versus soft-label distillation, progressing
  through 5k, 20k and all retained pseudo reviews. Six epochs per arm.
- Runs on the local Jetson Orin GPU. No Hyperagent use or infrastructure purchases.

The learning curve is a progressive curriculum, not three independently trained
sample-size comparisons. No promise of 90% accuracy or beating the teacher is made.

[Protocol](PROTOCOL.md) · [Data preparation](data.py) · [Student](model.py) ·
[Training](train.py) · [Final evaluation](evaluate.py)

Full text, teacher target arrays, resumable training state and raw predictions are
kept outside git. A private `pseudo_reviews.jsonl.gz` export contains the retained
texts and soft targets. Results and downloadable weights will accompany completion.

## Stopped run

Both arms remained at 48.73–51.27% validation accuracy with training loss near 0.693. The run and automatic final evaluation were stopped; no official test predictions were made. All completed checkpoints and histories are preserved.

A synthetic two-class task and a 16-review memorization diagnostic passed, but the original setup also failed to learn a larger 2,048-review training-only diagnostic. Initialization measurements found the positional signal was 29.5 times the word-projection RMS. Further diagnosis is separate from this frozen run.

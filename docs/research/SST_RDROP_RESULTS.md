# SST CPU consistency and self-anchor ablation: exploratory report

## Status and scope
Two controlled continuation studies are complete. Their results are on the **original, repeatedly reused SST development set**, not a fresh evaluation. No original SST, IMDb or Yelp test file or answer was opened in this work. Seed 201 remains the previously fixed candidate for prospective independent evaluation; neither new nominee replaces it or the published v0.5 deployment recommendation. The 100% held-out goal has not been demonstrated.

The starting student has randomly initialized Transformer lineage, a pretrained WordPiece vocabulary, and supervision inherited from an SST-2-finetuned pretrained DistilBERT. In this continuation the anchor teacher is the frozen starting student, not a new external model; this does not remove the inherited pretrained knowledge.

## Experiment 1: matched dropout consistency
Each arm uses the same two stochastic dropout passes, one epoch, two paired seeds, the same examples/initialization/optimizer, and 70% smoothed gold CE plus 30% frozen-student logit distillation. The treatment adds 0.5 symmetric KL between passes; the equal-compute control adds zero. The trained checkpoints were frozen before dev scoring; the predeclared train-internal ranking selected R-Drop 401, not a dev-selected winner.

| Seed | Two-pass control | R-Drop | R-Drop − control, percentage points (paired grouped bootstrap 95% interval) |
|---|---:|---:|---:|
| 401 | 731/872 (83.83%) | 731/872 (83.83%) | 0.00 [−0.34, +0.34] |
| 409 | 727/872 (83.37%) | 727/872 (83.37%) | 0.00 [−0.46, +0.46] |

The unmodified seed-201 model scored 729/872 (83.60%) on this same reused dev. R-Drop added no observed accuracy at either seed in this experiment; this does not prove equivalence or generalize to other tasks or settings.

## Experiment 2: adaptive frozen-self-anchor ablation
After viewing experiment 1's dev results, we fixed and ran two new gold-only arms using the same two-pass schedule and matched seeds. Their old self-anchor controls were reused unchanged, not rerun. This is an **adaptive** comparison; it changes the whole CE/KL loss mixture and gradient scale, not only an isolated target source. Both new models were frozen before their own dev scores; train-internal ranking nominated gold-only 409.

| Seed | Gold-only | Reused self-anchor control | Gold-only − control, percentage points (paired grouped bootstrap 95% interval) |
|---|---:|---:|---:|
| 401 | 730/872 (83.72%) | 731/872 (83.83%) | −0.11 [−0.92, +0.69] |
| 409 | 727/872 (83.37%) | 727/872 (83.37%) | 0.00 [−0.69, +0.57] |

The controls' dev scores were already known when this experiment was designed. Neither result supports a defensible promotion. Intervals are descriptive, grouped by normalized sentence, conditional on the repeatedly used dev data and these seeds.

## Preservation and tests
PR #15 baseline: `8319200a640e86ea1cffd9a2104bbc04c539e96b`. Both frozen studies retain all six full model bundles and six last optimizer/RNG resume states separately. `freeze.json`, per-model hashes, train-internal records, dev predictions, configuration/data/source locks and tests accompany the source/report bundle. The prior historical releases and negative findings are not replaced.

`python -m pytest -q`: **73 passed** both before and after training, offline. Exact replay/recovery is in `RECOVERY.md` in the source/report archive. Model prediction files include development predictions but not the development labels/text. The train-derived anchor cache is not independent data. The source experiment protocol and external evaluation gate are in `docs/research/SST_RDROP_CONTINUATION.md`.

Literature: [R-Drop](https://arxiv.org/abs/2106.14448); [Täckström–McDonald fine-grained sentiment data](https://github.com/oscartackstrom/sentence-sentiment-data), which is not cleared as a standalone independent movie-sentence benchmark because of unresolved review-text rights, provenance, overlap and context dependence.

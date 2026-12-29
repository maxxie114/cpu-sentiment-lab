# Checkpoint stability: no candidate passed the stronger gate

After the phrase Transformer missed the IMDb teacher threshold by three test decisions, this separately frozen follow-up tested three equal-weight neural parameter averages. **None qualified. No additional official test evaluation occurred.** The original near-miss result remains unchanged.

The gate required at least **2,873/3,078 IMDb** and **702/872 SST** development decisions correct (10 and 9 more than the teacher). Weight averaging keeps a single Transformer at inference; it does not add a classical predictor or ensemble. No training occurred.

| Candidate | IMDb dev correct | SST dev correct | Passes both gates |
|---|---:|---:|---|
| strong_late | 2869 | 701 | False |
| strong_all | 2869 | 701 | False |
| all_refinement | 2866 | 702 | False |

This check does not establish that checkpoint variance caused the preceding three-review miss. It provides no evidence that these averages would beat the teacher. The screen stopped without lowering its criteria.

[Fixed recipes and gates](PLAN.md) · [Freeze](results/freeze.json) · [Full validation records](results/results.json) · [Independent recount](results/recount.json)

This is adaptive research on repeatedly used development data. The averages come from the same run and are highly correlated. The method is simple weight averaging under AdamW, inspired by SWA; it is not a replication of cyclic/constant-LR SGD SWA. No claim about official-test accuracy is made.

```bash
python experiments/phrase_checkpoint_stability_v1/evaluate.py --parent /path/to/phrase-run --out /path/to/new-stability-run
```

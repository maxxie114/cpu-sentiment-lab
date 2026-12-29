# Phrase-dropout robustness: validation gate failed

Two fixed continuations tested whether masking lexical evidence during training improves the standalone phrase Transformer. Each trained for 1,200 updates and produced one candidate by averaging weights from updates 600, 900 and 1,200. Neither candidate passed both prespecified validation gates. **No official test evaluation was performed.**

| Phrase dropout | IMDb dev correct / 3,078 | SST dev correct / 872 | Both gates |
|---|---:|---:|---|
| Required | 2,873 | 702 | — |
| 10% | 2867 | 703 | Failed |
| 25% | 2868 | 703 | Failed |

The preceding model remains at **91.960% IMDb / 79.901% SST**, versus the classical teacher’s **91.972% / 79.023%**. It misses the strict IMDb requirement by three decisions. This failed development screen does not change those official scores or establish an improvement.

This was an adaptive follow-up after the preceding benchmark result was known. Development data have been reused across studies. No test errors were used for training or selection. Neither masking rate was selected for deployment, and the acceptance gate was not relaxed.

The model remains a single attention-based Transformer at inference. Teacher margins and per-feature explanation targets are training-only; no classical model or auxiliary prediction head is needed at inference.

[Training protocol](PLAN.md) · [Frozen recipe](results/freeze.json) · [Validation records](results/results.json) · [Independent recount](results/recount.json)

```bash
python experiments/phrase_robustness_v1/train.py --parent /path/to/phrase-run --out /path/to/new-run
python experiments/phrase_robustness_v1/report.py --run /path/to/new-run
```

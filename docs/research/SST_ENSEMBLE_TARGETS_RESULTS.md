# Fixed mixture versus single-teacher targets: exploratory result

## Binary primary-model result
On the **original repeatedly reused SST development set**, two new continuations trained with a fixed four-source target mixture scored lower than their existing matched single-teacher controls:

| Seed | Mixture target | Existing teacher control | Mixture − teacher | Corrected / newly wrong |
|---|---:|---:|---:|---:|
| 461 | 727/872 (83.37%) | 730/872 (83.72%) | −0.34 pp | 0 / 3 |
| 467 | 726/872 (83.26%) | 731/872 (83.83%) | −0.57 pp | 0 / 5 |

The predeclared mean difference is **−0.46 percentage points**, with descriptive normalized-sentence grouped bootstrap 95% interval **[−0.80,−0.17] pp**, conditional on these two continuation seeds and repeatedly reused dev examples. Although this interval lies below zero on this corpus, the study is adaptive to many earlier dev analyses and is **not independent validation** or a general statement about teacher ensembles. The historical train-internal rule nominated mixture-467 before this dev scoring; it does not replace seed201 for the previously planned independent evaluation or change the published deployment recommendation. No original SST, IMDb or Yelp test inputs or answers were opened.

The primary model remains the original binary-output Transformer whose lineage began with random weights. It inherits pretrained SST-2 DistilBERT supervision and a pretrained WordPiece vocabulary; it is not pretraining-free. The four-source mixture is a **training target only**; it is not an inference ensemble, new primary model, alternate benchmark or new human label.

## Method, cost and limitations
After the fixed 1,206 human-labeled train phrases were selected without model predictions, the target mixture was formed as equal probabilities at T=2.5 from four role-fixed sources: the original pretrained SST-2 DistilBERT teacher; frozen seed201; the historically deployed v0.5 student; and the separately initialized, SST-trained 192-wide pretext student. Every source margin was clipped to ±5 before conversion. The v0.5 and seed201 models share lineage; the pretext student used unlabeled IMDb train-text pretraining and inherited pretrained-teacher knowledge. These are correlated, trained sources—not four independent gold judges. Source roles were selected after earlier reused-dev research, and the comparison changes confidence and sometimes polarity, so it does not identify an individual source's contribution.

The mixture target disagreed in polarity with the original teacher on **6/1,206 training phrases**, and with original gold polarity on 12/1,206. This post-selection count did not choose samples or models. Both new arms used the same input IDs, 38 update plans, 70/30 root CE+frozen-self anchor and both gold/target KL graphs as the already-completed teacher controls. Paired pre-forward dropout RNG traces matched exactly before the new freeze; old controls were not rerun. Source inference used two deterministic passes for each of the three student sources, plus the previously computed original teacher cache. **Its end-to-end time was not recorded**, so no total-compute comparison is claimed. Per-arm training/checkpoint seconds and cumulative peak process RSS are in `freeze.json`; they exclude unmeasured mixture-source inference.

## Integrity and preservation
The mixture cache SHA256 is `40549ad4360ec1baa62e2295abd3c65e9aec6f1363b84eefa40b6dfea41c466d`. Each role's model/vocab hash and each published source-archive hash were verified, and all source token IDs matched. The old teacher-control freeze is `623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a`; the new freeze is `979dfad5b8c6e292e9700837f183e1dcde78844bb7bc625e61908e524424318e`.

All **six** separately SHA-bound optimizer checkpoint payloads verified and both terminal checkpoint model tensors matched their frozen inference bundles. **116 offline tests passed** before and after training, including probability-mixture conversion and exact previous-target graph equivalence. Inherited code matched merged PR #23 `fb4e39632403f4f483fc4188856e30cc11e71e50` byte-for-byte. This delivery is an additive overlay, not a stale full-tree replacement. Exact recovery and all terminal/intermediate checkpoints accompany the source and manifest; raw SST train trees and pretrained teacher weights are not redistributed here.

Background: [soft-target distillation](https://arxiv.org/abs/1503.02531) and the [SST corpus](https://aclanthology.org/D13-1170/) do not validate this particular mixture or provide a fresh evaluation.

[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-xi-conclusions-and-accountability"></a>

# Part XI. Conclusions and accountability

## 58. What the project established, and at which level

### A practical classifier and three distinct kinds of progress

**First, the small CPU project shipped usable artifacts.** The initial baseline was strong enough to prevent an easy narrative of neural superiority. The v0.3.0 model showed that a teacher-free, locally tokenized random-init Transformer could clear 80% as a secondary benchmark point estimate. The v0.5.0 student made useful gains with a richer information budget and remained an offline model at inference. Both are meaningful, but their training resources differ.

**Second, the search uncovered failure modes of the evaluation itself.** The most consequential result was not the largest raw percentage. The 10.31-point internal difference demonstrated that a seemingly minor change in which related training phrases were available could dominate model changes of a few tenths of a point. The polarity audit made the mechanism more specific: access to a long phrase could be actively misleading when its label conflicted with that of its enclosing sentence. The whole-component work then showed that exposure controls have a price in sample size and relevance. The source of that price was not wholly identified.

**Third, a smaller student benefited from freshly cross-fitted lexical supervision.** The four-fold replication improved against two controls, not just an artificially damaged one. It used a plain student at inference. The result survived multiple ways of summarizing the existing predictions, including removing large dependency groups. But those summaries cannot reassign the original training rows. The later grouped sparse study changed the training membership; the final Transformer study would have tested that change on the student itself. Training those students did not complete the test.

### Which results should not be combined

- The original teacher’s 92.26% is on the previously used SST test. Its 90.94% is on development. Neither is the student’s accuracy or a claim about freshly trained compact lexical models.
- The earlier 92.94% internal selection signal is not the later 90.90% phrase-retained diagnostic. They share a general caution but have different students, cohorts and interventions.
- The 82.76% v0.5.0 test result and the 84.40% exploratory development maximum are not paired evaluations. A higher number on the latter does not establish a deployment gain.
- The 82.656% compact-student result has 9,744 correlated decisions from four historical training folds. The final panel had a different 12,094-decision-per-policy plan, of which no real scoring result was recorded.
- Lexical model scores, probability averages, nearest-neighbor label agreement, teacher imitation, training fit and generated minimal pairs answer different questions. None is a substitute for independently measured binary sentence accuracy of the released student.

### Which negative results were informative?

Negative findings came in more than one form. GRPO-style refinement lost its advantage at the prespecified endpoint. Several interventions, including lexical priming and the first tree relationship, had small positive point changes that did not establish robust gains. The depth and disagreement-mining comparisons moved in the wrong direction. The representation and clause branches demonstrated that a training signal could be learned without improving the downstream result. The spelling, lexical-basis and family-weighting comparisons showed why an ordinary baseline is necessary even when a randomized control seems compelling. The plain-rank near tie bounded the claim of specificity; it was not an equivalence test. An infeasible matching problem, a failed enrollment gate and a cancelled unscored panel are different again: none supplies a zero-effect estimate.

## 59. Changes that were considered but never established

| Proposal or early interpretation | Disposition in the retained record |
|---|---|
| Use a larger parameter ceiling as the objective | Not the initial design. The CPU study prioritized measured fit and inference cost. |
| Treat the faster reward run’s favorite checkpoint as the fixed-budget winner | Rejected by the matched final comparison. A standard repeat of the same sampled formulation was not the chosen later program. |
| Center representation targets because the student might match only their mean | Train-only comparison did not meet that rationale; the proposed centered retraining was skipped. |
| Train another student from the alternate multilingual teacher mixture | Teacher complementarity existed but the fixed combination failed its gate. |
| Replace the candidate with the best dev seed or choose a blend after the fact | Not the nomination protocol. Seed 201 remained fixed and the weight path selected the unchanged incumbent. |
| Treat movie clips, overall review ratings, document-edit labels or model votes as fresh written-sentence gold | No such independent benchmark was accepted. The blinded annotation workflow remained a protocol and synthetic check. |
| Broad-source 1,206-slot flow; subsequently relaxed two-slot exchange | Both failed before fitting. The tested comparison was a fresh 1,205-slot design. |
| Short, 24-step L2-SP follow-up | Superseded before treatment training by the complete 126-update design. Historical 24-step trajectories elsewhere were real but were not that intervention. |
| Half auxiliary examples in fresh teacher replay | Replaced by 12 teacher-only views appended per batch to preserve the full labeled passes. |
| Attribute the improvement specifically to ratio reweighting | The proxies agreed too often to isolate this, and reordering did not establish superiority or equivalence. |
| Correct previously reported scores by subtracting a group or phrase effect | Unsupported. The student, cohort, sample size and comparison change across studies. |
| Infer final grouped performance from synthetic outputs, earlier students or stored weights | Not permissible. No real predictions were produced for the final comparison. |

## 60. CPU accounting, coordination cost and cancellation

The project ran on existing CPU resources. A stage’s **elapsed wall seconds**, process **CPU seconds**, and conservatively **charged reservation seconds** describe different quantities. CPU seconds can exceed elapsed time with multiple threads. An abandoned reservation can use its full allowance in a conservative study ledger even if the computation ended earlier. Neither figure is the dollar price of an assistant conversation. The CPUs doing the learning were not the expensive language model tokens doing the coordination.

The owner’s cost question followed a period of unusually intensive assistant activity. The historical usage display reported **$940.96 current-period usage**, with **$920.96 bonus-covered**, and model rows of **$874.925 Astra**, **$61.521 Terra** and **$3.885 Sol**. A later usage-ledger snapshot during the first retrospective reported approximately **$945.73** for the current period beginning 26 December UTC. Its three named research conversations were approximately **$879.70**, **$62.10** and **$3.90**, with about **$0.03** of other usage. The conversation view and the model rows are not the same breakdown; the snapshots are not simultaneous. These were credit-accounting amounts, **not a statement of the owner’s cash payment**, and not a new billing query made for this document.

An earlier delegate disclosure recorded two external search amounts of $0.028 and $0.007, totaling **$0.035**. That is a specific historical disclosure, not a claim that all external-service components over the entire project summed to that amount. It should not be added to the later period total as though known to be uncounted. No defensible calculation converts a recollection of roughly $850 of available bonus balance into an exact overnight spend without timestamped balances, accruals, coverage and the associated ledger. The later $945.73 figure is not an end-of-project invoice either.

The strongest supported attribution is by conversation. The Astra research conversation dominated the recorded total. It held more than 3,600 message records including tool traffic by the time of the first retrospective. That is not 3,600 human questions and not a token count. Repeated long-context coordination, code generation, audits, recovery and archive handling, monitoring and handoffs plausibly explain a substantial burden. The available accounting does not divide the cost among individual experiments or tell how much a particular check would have saved if omitted. There is no basis to invoice the final 22-minute fit for the entire conversation.

There was genuine value in paired controls, independent arithmetic checks, careful data boundaries and preserving failures. There was also duplication. Multiple near-equivalent status checks and delivery verifications accumulated. Small dev effects repeatedly led to additional branches after the limits of that split were already apparent. Some reviews concerned drafts that were subsequently superseded. Most visibly, a one-object-at-a-time recovery policy repeatedly reconstructed the full panel before issuing each receipt. That was protective but costly. A reliable machine budget was not a sufficient budget for an autonomous assistant. The process lacked an effective cumulative credit checkpoint tied to the value of the next decision. The owner’s cancellation, not attainment of the accuracy goal, ended research.

## 61. Final disposition

| Item | Status at the documentation cutoff |
|---|---|
| SST recommendation | v0.5.0 IMDb continuation, 82.76% on the previously used original test |
| Teacher-free supervised scratch milestone | v0.3.0, 80.29% on that secondary benchmark |
| Candidate for an independent comparison | Seed 201, 83.60% on reused dev only; no fresh human benchmark result |
| Best observed lexical-transport endpoint | Old 467, leading projection, 84.40% on reused dev; secondary, not promoted |
| Strongest clearly separated review benchmark in this history | 91.97% classical IMDb; a different task |
| Final grouped Transformer panel | All 30 trained, stored and archived; 16 confirmed independent recovery receipts at cancellation; **not jointly frozen for scoring and not evaluated** |
| Promoted independent ≥90% SST student | None |
| Research state | Cancelled. Subsequent export and this retrospective are documentation and preservation only. |

The most defensible ending is an unanswered comparison with its artifacts intact. The project demonstrated a way to ask a stronger question about exposure and lexical supervision. It did not receive permission to finish answering it. No claim in the rest of the archive changes that boundary.

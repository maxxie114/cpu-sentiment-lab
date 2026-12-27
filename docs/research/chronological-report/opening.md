[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

# What the student learned

**A chronological research history of `sentiment-transformer-experiment`**

**Max Xie’s CPU sentiment project · 26–27 December 2026 · Through the archival handoff and release `archive-2026-12-27`**

Technical retrospective for repository review. All measurements below are historical. Compiling this document involved reading existing reports and records, not training a model, loading a dataset, running inference, calculating another evaluation, or completing the cancelled study.

**The result in one sentence.** The project obtained a fully supervised scratch Transformer above 80% on a previously used binary SST test, a standalone student with pretrained-teacher supervision at 82.76% on that test, and evidence that lexical supervision could improve a separate compact Transformer inside training folds. It did **not** demonstrate independent 90% SST accuracy. The last 30 trained students have **no evaluation result**.

## Publisher’s verification and reading guide

This edition combines Hyperagent’s detailed retrospective with a **74-milestone Git timeline**, additional original result/configuration tables and a machine-readable source register. The scientific evidence cutoff is commit `ebf62d67ba1bbbdd0b63fb111078308b07d82064` (PR78). Main-narrative timestamps are attributed to Hyperagent’s retained activity records; the appendix uses independently read Git integration timestamps in **PST (UTC−08:00)**. These are different clocks and events, not interchangeable start times.

The primary report is one Markdown file. A [chapter index](../CHRONOLOGICAL_RESEARCH_INDEX.md) provides smaller reading files. The [source manifest](SOURCE_MANIFEST.json) records the exact revision, document hashes, first integration and last modification for 180 historical Markdown records. Source tables are copied without recalculating model outcomes. Original reports and their corrections remain unchanged.

**Current status:** research stopped; v0.5.0 remains the recommended SST checkpoint; the final 30 models were trained and archived but never scored. Historical “next step,” “do not launch,” or “not yet evaluated” statements describe their original stage and do not authorize a new run. The old 90% release gate was superseded only for archival publication of already existing weights, not for performance claims.

**Verification limits:** this is an editorial and artifact review, not reproduction of training or a new dataset evaluation. Historical activity times and account snapshots not present in Git are explicitly attributed to the retained retrospective; they are not independently verified billing. No dollars are assigned to individual runs without a supporting ledger. The supplied owner screenshot and the later account snapshot are different observations. All percentages retain their dataset, denominator and selection status.

### How to navigate the record

| Part | Question | Principal evidence |
|---|---|---|
| [I. The benchmark](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-i-the-benchmark) | What was predicted? What was held out? | Original splits, model cards, v0.1.0 |
| [II. Changing the learning signal](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-ii-changing-the-learning-signal) | Did reward refinement, phrase labels or distillation help? | v0.2.0–v0.5.0 |
| [III. Different tasks and a new nominee](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-iii-different-tasks-and-a-new-nominee) | Where did the 91% figures come from? Why seed 201? | v0.6.0, PRs 12–16 |
| [IV. Matched continuations](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-iv-matched-continuations) | Can another loss, tree relation or source improve an already trained student? | PRs 17–27 and the handoff to the full-root study |
| [V. Rebuilding the student](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-v-rebuilding-the-student) | What actually transferred from the teacher? | Full-root study, replay, edits, confidence, depth and contextual targets |
| [VI. Lexical and compositional interventions](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-vi-lexical-and-compositional-interventions) | Does changing the intended behavior help on natural sentences? | PRs 43–52 |
| [VII. Rethinking validation](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-vii-rethinking-validation) | How much of apparent generalization depended on phrase exposure? | PRs 53–62 |
| [VIII. Teaching a compact model](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-viii-teaching-a-compact-model) | Could a simple lexical classifier help a standalone Transformer? | PRs 63–71 |
| [IX. Dependence and the final design](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-ix-dependence-and-the-final-design) | Would the advantage survive a stricter partition? | PRs 72–77 |
| [X. The last run and cancellation](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-x-the-last-run-and-cancellation) | What completed, what stopped, and what was archived? | Real production receipts, PR78 handoff, weight archive |
| [XI. Conclusions and accountability](../CHRONOLOGICAL_RESEARCH_REPORT.md#part-xi-conclusions-and-accountability) | Which conclusions survive, and what did the work cost? | Decision record, corrections, limits, cost snapshots |
| [Evidence register](../CHRONOLOGICAL_RESEARCH_REPORT.md#evidence-register) | Where are the original records? | Repository paths, pull requests, dated records and release identifiers |

### Reading a number before comparing it

| Result | Population and denominator | Interpretation |
|---|---|---|
| 81.33% TF-IDF; 81.27% fine-tuned BERT; 78.64% scratch | Original binary SST test, 1,821 sentences | First project comparison of frozen representatives. The lexical and pretrained models differed by **one** sentence. |
| 80.29%, 1,462 correct | Same test, later supervised scratch student | A meaningful engineering milestone without pretrained weights or teacher labels. Not a fresh test. |
| 79.96% vs 80.29% | Same test, logit distillation vs matched CE | A dev gain did not carry to this comparison. |
| **82.76%, 1,507 correct** | Same test, v0.5.0 continuation | Retained SST deployment recommendation. Random student initialization, inherited tokenizer and pretrained-teacher supervision. |
| 92.26%, 1,680 correct | Same test, upstream SST-2 DistilBERT | Performance of the externally pretrained and task-fine-tuned teacher, not of a student. |
| 92.94% | Historical split *inside training* | Feature-student checkpoint selection signal. Wrong denominator for a benchmark claim. |
| 91.97% and 91.76% | Official IMDb test, 25,000 full reviews | Classical and sparse neural models respectively. Neither is the SST Transformer. |
| 82.6% vs 81.3% | UCI Yelp, 1,000 sentences | External restaurant-review check, incumbent vs new SST continuation. |
| 83.60%, 729/872 | Repeatedly used SST dev | Seed 201, nominated before that stage’s dev readout. No independent evaluation completed. |
| 84.40%, 736/872 | Same dev | Highest observed lexical-transport endpoint in the retained record. Secondary variant; not selected for deployment. |
| 90.90% vs 80.59% | Omitted training roots, 6,047 roots, two starts per condition | Deliberately different access to related labeled phrases. Not an SST test result. |
| 82.656% vs 81.619% | Later replication, 4,872 omitted training roots, two starts | A real within-design gain from lexical supervision over ordinary training. Not the final grouped run. |
| **No score** | Final grouped study, five blocks, two seeds, three treatments | 30 trained and exported endpoints. Neither a zero nor a result awaiting transcription. |

A difference of 0.1 percentage point on 872 rows is less than one whole decision for one model. Fractions of a decision appear when averaging matched starts. Conversely, a 10-point gap need not be an architecture improvement if the information available at training time has changed. These two observations explain much of the apparent contradiction in the project’s scores.

### Time, authorship and evidence convention

Times in this account are **UTC**, on 26 or 27 December 2026. Pacific time was UTC−8. Thus 05:23 UTC on the 27th was 21:23 on the 26th in California; the 18:25 UTC cancellation was 10:25 that morning. Minute-resolution headings generally mean *reported by that minute*, from an authored checkpoint or delivery note. They are not inferred Git timestamps or claims about the instant a tensor was written. Seconds in the final execution ledger come from actual stage records. A public protocol can precede fitting without constituting independent preregistration. A later report can describe an earlier run, and a higher-numbered PR can be acknowledged before a lower-numbered one.

The project began as **CPU Sentiment Lab** and continued under [maxxie114/sentiment-transformer-experiment](https://github.com/maxxie114/sentiment-transformer-experiment). Research and packaging work ran in the CPU environment; repository integration, CI review and publication were handled separately. Sol, Terra and Astra below identify the assistants coordinating different periods of the project, **not** the classifiers being compared. No orchestration model’s benchmark is a sentiment result.

The account combines a new chronology with edited technical sections from the project’s own retained public reports. Tables preserve the original comparisons, precision and measurement units. Where the original reports spoke prospectively, the surrounding chronology records what happened afterward. Human-readable package paths refer to the repository or the named archive, not a private machine. The final archive publication and PR78 status are attributed to the publisher’s handoff. The Hyperagent narrative was prepared from retained records; the publisher subsequently checked repository paths, headline results, source tables, the final archive and Git integration chronology against the pinned repository revision below. This documentation review did not rerun any experiment. No private transcript, temporary download capability, owner-only file identifier, individual prediction or SST text is needed to read this history.

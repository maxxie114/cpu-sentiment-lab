[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="evidence-register"></a>

# Evidence register

## 62. Reading the project record without reopening a benchmark

The evidence references in each chapter are intended to work as a crosswalk. The early source paths are relative to the repository root; an unqualified Python module in those chapters belongs to `src/cpu_sentiment/`. Some later paths are relative to the **named integration package**, because publication and directory naming were separate operations. The archive’s actual file tree, not an assumed path on the current main branch, controls. The following entry points distinguish a paper, a code revision and an executed comparison.

| Period | Primary record or repository reference | What it establishes |
|---|---|---|
| Benchmark | [Original results at the recorded baseline revision](https://github.com/maxxie114/sentiment-transformer-experiment/blob/3ed2cad/reports/RESULTS.md), [docs/DATA_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/DATA_CARD.md), [docs/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/MODEL_CARD.md) | Task membership, representative selection, known duplicates, three-model result |
| Reward refinement | [v0.2.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.2.0), [configs/rft-prespecified.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/rft-prespecified.json), [reports/rft/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md) | Same starting checkpoint, shared milestones and terminal comparison |
| Supervised expansion | [v0.3.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.3.0), [configs/scratch-plus.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/scratch-plus.json), [reports/scratch-plus/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md) | Scratch lineage, added labeled material and secondary benchmark |
| Distillation | [v0.4.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.4.0), [reports/kd/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md), [reports/kd/teacher-dev.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/teacher-dev.json) | Teacher versus student, matched CE, first logit study |
| Representation | [v0.5.0](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.5.0), [docs/repr/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/PROTOCOL.md), [reports/repr/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md) | Separate core and deployment decisions, conditional extra data |
| Multiple domains | [PR12](https://github.com/maxxie114/sentiment-transformer-experiment/pull/12), [configs/research-imdb-eval-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-imdb-eval-v1.json), [configs/research-yelp-eval-v1.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/configs/research-yelp-eval-v1.json) | Review and sentence denominators, selection prior to evaluation |
| Confidence, trees and disagreement | [PR13](https://github.com/maxxie114/sentiment-transformer-experiment/pull/13), [PR14](https://github.com/maxxie114/sentiment-transformer-experiment/pull/14), [PR15](https://github.com/maxxie114/sentiment-transformer-experiment/pull/15), [reports/hardteach/report.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/hardteach/report.json) | Seed-201 lineage and alternative interventions |
| Continuations | [PR16](https://github.com/maxxie114/sentiment-transformer-experiment/pull/16) through [PR21](https://github.com/maxxie114/sentiment-transformer-experiment/pull/21) | Auxiliary replay, dropout, root supervision and contrastive geometry; distinguish a handoff from a fit |
| Composition and source coverage | [PR22](https://github.com/maxxie114/sentiment-transformer-experiment/pull/22) through [PR27](https://github.com/maxxie114/sentiment-transformer-experiment/pull/27) | Triple, target, mixture, corrected cohort and average controls |
| Execution base | [Pinned PR27 tree](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7) | Source inherited by later phases. This is not a claim that PR27 contains later results. |
| Full root to grouped control | Individual PR and file references at the head of Sections 19–51 | Frozen comparisons, separate read-only analyses, corrected interpretations |
| Final engineering | [PR76](https://github.com/maxxie114/sentiment-transformer-experiment/pull/76), [PR77](https://github.com/maxxie114/sentiment-transformer-experiment/pull/77) | Structural compilation and synthetic execution, not real outcomes |
| Final handoff | [PR78](https://github.com/maxxie114/sentiment-transformer-experiment/pull/78), `run-summary.json`, `final30-weights.json`, `WEIGHTS.sha256`, [archival release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27) | 30 trained, exported models and a deliberately absent score |

### Chronology and traceability limits

The original milestone notes are particularly useful for facts that a cleaned source tree can obscure: the interrupted seed-29 CE attempt; the scheduler and worker distinction; the different treatment of a planned and abandoned arm; the failed matching amendment; the chronology of exposure audits; the production storage refusal followed by a later successful admission; and the incomplete receipt prefix at cancellation. The report uses their summarized facts, not private conversation links or personal recovery paths. Delivery messages give an upper bound on when a fact was known, not a Git author date. Apparent overlaps in the timeline often reflect one study’s training while another study’s code, results or correction was being integrated.

The authors’ contemporaneous materials were the source for the technical tables and edited method descriptions in Parts V–IX. The archive names below locate the actual underlying writeups independently of repository directory conventions. Hash prefixes are for identification only, **not** a substitute for a full manifest or a signature. They refer to retained project documents and packages, not private training artifacts. The retrospective is intentionally limited to retained evidence: it cannot supply missing original per-seed reports, an independently timestamped preregistration, complete historical billing by action, retention guarantees, or model results for unexecuted proposals.

| Chapter | Retained source or result package | SHA-256 prefix |
|---|---|---|
| 19 | `sst-full-root-pr27-source-results.zip` | `06e712be0c1b5328` |
| 20 | `sst-fresh-seed-prefit-v1.zip` | `d749bf33f32dbbeb` |
| 21 | `sst-transfer-gap-audit-v1.zip` | `7f08150fb5030f04` |
| 22 | `sst-nine-arm-results-v1.zip` | `0bdaaf91791ea453` |
| 23 | `sst-confidence-results-v1.zip` | `b0277f8d3f368e17` |
| 24 | `sst-depth-six-results-v1.zip` | `65ac0b3827fa2b4f` |
| 25 | `sst-type-context-results-v1.zip` | `a7b16843185861a0` |
| 26 | `sst-lexical-transfer-diagnostic-v1.zip` | `69c14f86e850ccd3` |
| 27 | `sst-lexical-prime-results-v1.zip` | `5cdf3fc458486f6e` |
| 28 | `sst-lexical-readout-v1.zip` | `fce2f9671f5d2630` |
| 29 | `sst-lexical-transport-results-v1.zip` | `12a59afdecde30fe` |
| 30 | `sst-error-overlap-43-clean-v1.zip` | `9c48ab1c00b4b4dd` |
| 31 | `sst-clause-interaction-screen-v1.zip` | `f41d756016f078fa` |
| 32 | `sst-clause-interaction-results-v1.zip` | `cc3894c9bb6a67ec` |
| 33 | `sst-clause-geometry-v1.zip` | `1f71a0e698e425d1` |
| 34 | `sst-clause-center-results-v1.zip` | `bf4043aa1f752748` |
| 35 | `sst-training-span-audit-v1.zip` | `7372a527156f9d9b` |
| 36 | `sst-training-span-transformer-results-v1.zip` | `5ef78a44574787fb` |
| 37 | `sst-training-span-polarity-v1.zip` | `68f615007abedeef` |
| 38 | `sst-training-spelling-screen-v1.zip` | `3f57938ef66baece` |
| 39 | `sst-family-weight-results-v1.zip` | `c0bc9cd6e908f8b5` |
| 40 | `sst-independent-evidence-planning-v1.zip` | `112aa432e0b4f742` |
| 41 | `sst-lexical-basis-results-v1.zip` | `19ae75d917c97984` |
| 42 | `sst-lexical-complement-results-v1.zip` | `d24ed12fb8edbc32` |
| 43 | `sst-nested-student-results-v1.zip` | `78f34c967722a7ef` |
| 44 | `sst-nested-replication-results-v1.zip` | `640301bd24615032` |
| 45 | `sst-nested-lexical-proxy-audit-v1.zip` | `f7273ea7a149ebc6` |
| 46 | `sst-plain-rank-results-v1.zip` | `fc04e5e2cc81096a` |
| 47 | `sst-training-pair-novelty-v1.zip` | `515191fcba4357e0` |
| 48 | `sst-training-component-feasibility-v1.zip` | `17c6d0817763a881` |
| 49 | `sst-training-component-sensitivity-v1.zip` | `4092ff69ce3678df` |
| 50 | `sst-grouped-lexical-results-v1.zip` | `f5e23b219e142011` |
| 51 | `sst-rootless-control-results-v1.zip` | `7588779494a4e01a` |
| 52 | `sst-grouped-student-preflight-v1.zip` | `2dc767095b884048` |
| 53 | `sst-grouped-student-adapter-v1.zip` | `1a3e5e80a1b1bd3b` |

### Terminology used in the records

- **Root** means a complete training sentence. A phrase may have a human label of its own that differs from the enclosing root’s label. **Omitted** means unused by the fit predicting that root, not never used elsewhere in the study.
- **Start** refers to a random initialization or a continuation stream as specified locally. **Paired** means the comparison preserves linked decisions. It does not turn overlapping fits into independent training runs.
- **pp** means percentage points, not percentage change. **Fixed/lost**, **repairs/regressions** and **left-only/right-only** are ordered by the named comparison. **CE** and **log loss** are lower-is-better. Matching the hard decisions does not imply equal likelihoods or calibration.
- **Freeze** refers to the binding required for the particular analysis. A completed fit, an archive hash, a backup receipt and a joint scoring freeze are different events. Only the first three occurred in the final study, and independent returned-copy receipts covered only the confirmed prefix.

**End of the main narrative.** The publisher-verified chronology, supplementary tables and source register follow. Research remains stopped; the appendices add no model evaluation.

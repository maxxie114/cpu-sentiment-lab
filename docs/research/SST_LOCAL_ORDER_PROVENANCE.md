# Evidence and independent evaluation audit for SST local order

## Why distinguish the interventions?

- [Pham et al., 2021, *Out of Order*](https://aclanthology.org/2021.findings-acl.98/) found that many BERT-based GLUE predictions survive word shuffling; their SST-2 analysis suggests that salient polarity words often go a long way. They studied different models and perturbations. This motivates a contrast over local orientation, not a prediction of our accuracy or a claim that all sentences require order.
- [Ribeiro et al., 2020, *CheckList*](https://aclanthology.org/2020.acl-main.442/) distinguishes held-out accuracy from tests of specific capabilities. Our authored probe holds word counts constant but changes which clause or referent carries the polarity. We call it a synthetic capability diagnostic, not independent human-annotated evidence or a replacement test.
- [Gardner et al., 2020, *Contrast Sets*](https://aclanthology.org/2020.findings-emnlp.117/) motivates local label-changing pairs and checking both members. Their IMDb subset consists of edits of **reviews** drawn from the Kaushik/IMDb setup, not verified fresh independent movie sentences. We did not retrieve that test or use its published scores for selection.

## Fresh evaluation candidates reviewed, not approved or opened

| Candidate | Provenance and exclusion decision |
|---|---|
| [Cornell sentence polarity v1.0](https://www.cs.cornell.edu/people/pabo/movie-review-data/) | Its [README](https://www.cs.cornell.edu/people/pabo/movie-review-data/rt-polaritydata.README.1.0.txt) says these are Rotten Tomatoes snippets with polarity inferred from fresh/rotten tags. [SST](https://aclanthology.org/D13-1170/) shares this underlying source. Reject as an independent movie-sentence test. |
| [Movie Rationales data card](https://huggingface.co/datasets/eraser-benchmark/movie_rationales/blob/main/README.md) | Review labels with evidence spans, not sentence polarity, and the card declares unknown license. [The original rationales paper](https://aclanthology.org/N07-1033/) traces documents to the Pang/Lee IMDb review collection. Reject as an independent labeled SST-style sentence test. |
| Previously released SST/IMDb/Yelp | Already scored and sealed for ongoing tuning. Do not read, resample, edit or retest them. |
| This stage's authored scope pairs | Explicitly authored without corpus examples. Side/role changes via same-word swaps; paired behavior of the locked nominee and initial checkpoint only. Not a human-labeled benchmark. |

No new independent human-labeled movie sentence set is verified here. A defensible next evaluation needs source and license documented; a collection period and corpus separable from the training/pretraining sources where possible; a human labeling rule including ambiguous/neutral exclusions decided without any model scores; normalized and near-duplicate audit against allowed train/dev materials; immutable split/label hashes; and frozen selection before revealing aggregate results. Do not open old test files to screen candidates. Until these conditions are met, describe all original SST-dev gains as development evidence only.

Further candidate checks:

- [MOBO v0.2](https://zenodo.org/records/6348894): has human-annotated sentence spans, but its movie component is explicitly derived from Stanford IMDb; the different book components are out of domain. CC BY 4.0 on the record is not proof of non-overlap or clearance of all upstream text rights. Do not open the archive in this phase.
- [Garcia et al. / POM](https://arxiv.org/abs/1902.10102) and the [first-party release README](https://github.com/eusip/POM): promising distinct source (spoken movie reviews with expression- and token-level targets/polarity), but download requires registration, original terms were not verified, and transcript spans are not automatically sentence labels. No registration, transcript retrieval, or corpus scoring here. Future protocol if legitimately accessible: predefine sentence-level aggregation and exclusions (single movie-target opinion only, no label disagreement/ambiguity), group by speaker/movie, preverify source dates and train overlap, keep frozen candidate and incumbent, and reveal all eligible aggregate outcomes at once. Only claim external transfer on spoken annotations, not an original SST score.

## Specification for a later fresh human test (not executed)

The next accuracy claim needs an independently constructed or rights-cleared sentence benchmark, rather than another pass over SST dev. Before acquisition or labeling, define the target (the writer's evaluation of the film itself), label vocabulary, handling for neutral/mixed/unknown cases, license/retention policy, and source date range. Prefer reviews first published after training-source snapshots and ancestor cutoffs when those can be established. Confirm identifiable content provenance and keep film/source/reviewer groups intact. No contacting reviewers, annotators, purchasing services, or accepting a dataset license on the owner's behalf was done here.

For text with confirmed rights, preregister immutable content hashes and an exact/near-duplicate comparison to *allowed* training/development material before seeing labels. Have three independent human reviewers, blind to model predictions, apply the same target-focused rubric; report agreement and the rate of uncertain/mixed cases. Predeclare whether clear-majority items are the primary binary accuracy denominator and report coverage so filtering is visible. Keep an explicit negation/concession challenge subset distinct from a naturally sampled prevalence estimate. Do not use gold disagreements to recast either evaluation as a tuning dataset.

Freeze model bundle, tokenizer, threshold, preprocessing, abstention rules, and deployment/auxiliary ranking before the external labels are revealed. Compare a fixed incumbent and one fixed nominee using paired clusters and uncertainty, publish aggregate counts/coverage and a data card, and never use the protected original SST/IMDb/Yelp sets as a shortcut. Synthetic adjective swaps are pedagogical probes, not a substitute for this process.

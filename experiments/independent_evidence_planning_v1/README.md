# Planning independent evidence for a 90% accuracy claim

**900 correct out of 1,000 is a 90% observation. It is not a one-sided 95% lower bound of 90%.** For a fixed model and 1,000 genuinely independent binary items, that exact lower bound is **88.30%**. The first count sufficient to reject a population success rate of at most 90% at the one-sided 5% level is **916**. The difference matters when communicating results.

This is data-free planning, not an evaluation. No model, reviews, labels or prediction files were opened. No rights-cleared, representative, independently labeled new benchmark is established here. The owner's existing requirement (at least 90% with defensible independent evaluation before publishing new weights) remains unchanged. The stronger one-sided statement is optional and distinct. Neither a nominal sample size nor eligibility under one calculation authorizes publication.

## What independent observations would support

| Independent binary units | Correct for an observed 90% | One-sided 95% lower bound there | Correct for stronger statement | Chance of meeting stronger count if true rate is 92% |
|---|---:|---:|---:|---:|
| 100 | 90 | 83.63% | 96 | 9.03% |
| 250 | 225 | 86.31% | 234 | 21.03% |
| 500 | 450 | 87.51% | 462 | 41.08% |
| 1,000 | 900 | 88.30% | 916 | 70.41% |
| 1,500 | 1,350 | 88.63% | 1,370 | 84.12% |
| 2,000 | 1,800 | 88.83% | 1,823 | 92.37% |

At a hypothetical true rate of 90%, 1,000 independent items give a 52.66% chance of observing at least 900 correct, but a 4.85% chance of at least 916. For any finite independent sample, even zero errors cannot establish perfect population accuracy.

### Sample planning, not predicted model performance

On a grid of 50 to 3,000 independent binary units in steps of 50, these are the first grid sizes giving at least 80% probability of clearing the stronger rule. The three true rates are **illustrations, not estimates of any project model**. Discrete cutoffs make power uneven; these are not minimum sizes over every integer.

| Assumed rate | First grid size | Required correct | Power | Expected candidates screened at 75% / 50% binary eligibility |
|---|---:|---:|---:|---:|
| 92% | 1,350 | 1,234 | 80.42% | 1,800 / 2,700 |
| 93% | 550 | 507 | 80.04% | about 733 / 1,100 |
| 95% | 250 | 234 | 87.50% | about 333 / 500 |

Screening loads are the expected number of independent candidate draws at constant eligibility, not guaranteed counts, completed annotations, or a recruitment plan. Eligibility must be defined without model outputs. The estimand is accuracy **conditional on the prespecified binary population**; also report exclusions and full-category coverage.

## Why more sentences need not mean more independent evidence

Suppose 1,000 sentences come from 100 independent groups of ten. Within each group, with probability ρ all ten results come from one shared Bernoulli outcome; otherwise all ten are drawn independently. This mathematical illustration has within-group correlation ρ, but it is not an empirical model of movie reviews. The same correlation can arise from other joint laws with different tails.

| ρ | False positive probability at the independent cutoff of 916 when p = 90% | Critical count under this exact group law | Power at p = 92% under that count |
|---|---:|---:|---:|
| 0 | 4.85% | 916 | 70.41% |
| 0.10 | 11.05% | 921 | 51.08% |
| 0.30 | 20.29% | 929 | 32.31% |
| 1 | 32.09% | 960 | 9.03% |

Only attainable success counts are reported. With perfect dependence, 960 corresponds to 96 of 100 independent groups, not 960 independent events. Do not transplant these illustrative thresholds into real reviews. Unequal groups, shared films, authors, outlets and sampling probabilities need a defensible design and prespecified grouped analysis. Variance-equivalent sample counts in the JSON illustrate precision only, not a replacement binomial sample size.

## Proposed evaluation workflow

1. Follow the [original source roster and rights audit](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/research/INDEPENDENT_SOURCE_ROSTER.md). Approve source rights, target population, inclusion probabilities, group identifiers, overlap exclusions and a fixed sample size **before** evaluation. Use genuine review sentences. One random sentence per review reduces one dependence source but does not ensure film, author or publisher independence. Equal weighting of reviews can target a different quantity from equal weighting of sentences. Fix that choice explicitly. If sampling and annotation are unavailable, stop without claiming evaluation.
2. Use separate pilot and final material, independent human judgments blind to ratings, provenance and model outputs, and a fixed rule for positive, negative, neutral, mixed and unclear cases. Report agreement, adjudication, all coverage and exclusions. Do not derive human sentence labels from review ratings, teacher predictions or a language model. Do not expand the sample in response to scores.
3. Preserve seed201 as the single fixed nominee. Disclose its random student origin, pretrained WordPiece vocabulary and pretrained SST-2 teacher supervision; unknown upstream exposure can remain. Authenticate the model, evaluation script and data freeze. Evaluate once. If comparing to v0.5, retain the pairing and prespecify multiplicity and cluster handling. A paired improvement test is not a test of a 90% absolute floor.
4. Report the observation and the uncertainty appropriate to the actual design. Use the independent-binomial calculation only if its assumptions are justified. Name any newly collected corpus distinctly: it cannot be relabeled as the original SST test. Leave all historical SST, IMDb and Yelp tests sealed. No checkpoint or evaluation gate is changed by this planning calculation.

## Computation and checks

For n independent items the nonrandomized critical count is the smallest attainable k with `Pr(Binomial(n, 0.9) ≥ k) ≤ 0.05`. The code sums integer binomial numerators at rational success rates with denominator 100ⁿ. The exact one-sided lower bound solves `Pr(Binomial(n, L) ≥ observed) = 0.05` (zero for zero successes). In the group example the error-count distribution is the convolution of the independent group laws. A second implementation conditions on the number of shared groups and the successful shared groups; the other sentences are binomial. The [recorded SciPy check](checked.json) compares 600 independent tail probabilities, 16 bounds and 39 grouped probabilities. Maximum absolute difference <1.65 × 10⁻¹⁴. No empirical scores or simulated annotations enter either computation.

[Scope and assumptions](PLAN.md) · [All results](analysis.json) · [Reproduction](plan.py) · [Tests](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_plan.py
python -B -m unittest -v test_plan
# Optional independent numerical check (NumPy and SciPy)
python -B verify_plan.py --scipy
```

Suggested location: `experiments/independent_evidence_planning_v1/`. The default verifier and 12 tests use only the standard library.

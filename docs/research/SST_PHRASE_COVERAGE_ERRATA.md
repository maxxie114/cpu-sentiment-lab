# Coverage study: final additive corrections

This post-run erratum supplements—not replaces—the original feasibility designs, results and audit addendum. Preserve those historical documents and all original model, optimizer, lock and report files unchanged.

## Canonical root matching, not raw-text equality
Where `SST_PHRASE_COVERAGE_DESIGN.md` says “exact text+5-grade multiset,” read **an exact multiset match on canonicalized root text plus the original 0–4 grade**. The matching key casefolds, applies Unicode NFKC, normalizes bracket tokens, and collapses whitespace. A post-run audit matched all 8,544 tree roots to the fine-training multiset by that key and grade. Their raw strings differed in 8,345 matched pairs; 8,342 differences were resolved by casefolding alone. Thus this was not an exact raw-string match.

The same post-run audit independently traced all 1,205 selected broad phrases to their recorded designated training-tree witness paths: exact node text and grade, binary label, distinct witness root, prior selected-phrase exclusion and prior designated-root exclusion were checked. This does **not** mean the selected broad phrase strings are absent elsewhere in old-source trees: the previously reported 51 exact-key overlaps across 72 old-source trees remain.

## Feasibility and flow qualification
The original 1,206-slot maximum-flow construction matched 1,205 under its stated representative, root and exclusion rules. Its reported unmatched bucket is an outcome of that flow; it does not by itself prove that no individual length-61 candidate exists or that every conceivable representative/assignment strategy must fail. The five padding-preserving two-slot exchange attempts also failed under their separately stated model-free rules. Neither protocol was carried forward as a successful 1,206-slot experiment. The actual four-arm comparison is the separately declared 1,205-slot design.

SciPy **1.13.1 was observed after the run**, and reconstructing the selection in that environment reproduced the cohort digest. However, SciPy was **not included in the original study lock's runtime metadata**. CSR conversion may reorder graph edges, so the code's hash-ranked edge insertion must not be described as an independently enforced solver traversal order. Neither later observation nor replay supplies an independently protected pre-run environment pin. A future study should record and independently commit its complete solver environment and deterministic tie-breaking rules before selection.

The post-run audit also compared both seeds' final post-update checkpoint RNG states, in addition to their previously checked pre-forward traces: both pairs matched exactly. Identical RNG states and tensor shapes do not imply identical masks on semantic tokens when input texts differ. The post-run audit record `postfit-canonical-rng-audit.json` has SHA256 `b130f10a8cae5e5ff0d63bc3f92127ea87119fae02723739cbb9a0938db2e026`.

## Additional cohort-screening difference
See `SST_PHRASE_COVERAGE_LABEL_AUDIT.md`: 27 of the 1,205 selected old-source keys have at least one neutral-labeled occurrence in the 6,039 eligible training-root trees, compared with none of the 1,205 selected broad-source keys. The old and broad cohorts used different conflict-screening scopes. This is not proof an individual label was wrong or an explanation for the dev difference.

The +0.17 pp reused-dev result remains exploratory; no fresh held-out score or revised deployment recommendation is claimed. The seed201 nominee remains fixed. The local lock was created after cache generation; there was no independently protected precommit, and later audits do not create one retroactively. No original SST/IMDb/Yelp test input or answer was opened for these audits.

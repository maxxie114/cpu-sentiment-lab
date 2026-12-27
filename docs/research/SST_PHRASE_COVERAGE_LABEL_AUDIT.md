# Post-run supplementary label-conflict audit

This is a **later diagnostic**, after fitting, freeze and reused-dev scoring. It does not change the original models, selection, predictions or reported +0.17 pp paired mean. A delayed independent feasibility review identified that the old cohort's original conflict screen considered only selected triple endpoints, while the broad cohort's screen considered occurrences in eligible training-root trees. We independently checked the actual frozen cohorts using normalized exact keys and the same eligible-root definition.

Of 8,544 source train trees, 6,039 met the historical replay-root, unambiguous normalized-root and held-key exclusions. Across these trees:

| Selected cohort | Phrase keys with ≥1 neutral-labeled occurrence | Keys with one observed binary polarity and no neutral occurrence |
|---|---:|---:|
| Old original 1,206 | 27 | 1,179 |
| Old reduced 1,205 used in the comparison | 27 | 1,178 |
| Broad 1,205 used in the comparison | 0 | 1,205 |

A selected old training example carries a non-neutral human phrase label, but the same normalized text can have a neutral-labeled occurrence elsewhere in eligible training trees. **This does not prove the selected gold label is wrong**, nor does the observed difference establish a cause of the reused-dev result. It does show that the two cohorts differ in their corpus-wide-within-eligible-trees neutral/conflict screening, in addition to phrase content, root breadth and difficulty. Exact-key checks do not resolve context, label subjectivity, near duplicates, held-out-root occurrences, or original test overlap.

The accompanying model-free `postfit-label-conflict-audit.json` has SHA256 `69f8d1222c4ae4ad405523d92dab96641ecdaaaa3717e7ffe83f6c1b90bbb1a4`; the accompanying script recomputes the counts using the pinned training trees and frozen private cohort reconstruction. No original test input or answer was accessed. The previously disclosed 51 broad phrase keys occurring inside 72 old-source trees, local precommit limitation, and independent-evaluation gate all remain unchanged. This supplement is additive to the already verified coverage release; it must not overwrite the original evidence.

# Paired displacement audit | measurement plan

## Question and boundary

The two arms in the preceding [clause transfer study](https://pub.hyperagent.com/api/published/pbf01MAVXC4J7_PY6FTN6R3P8VHFTY/sst-clause-interaction-results-v1.zip) both lost accuracy relative to their shared parent on repeatedly reused SST development data. The full intervention learned a synthetic behavior more strongly. These historical results are known. Is there a **repeatable difference in trained parameters** across the two shuffles, distinct from the changes that both continuations share? This is a retrospective training-state audit, not a causal explanation, accuracy estimate, independent validation or search for a better epoch. The criteria below are prospective for this analysis, not preregistration of the prior comparison. Use only original training receipts, the parent and four matched training trajectories; no development/test data, labels, per-example outputs, inference, gradient steps or edited models.

## Fixed inputs and arithmetic

Use the common `old-l2sp-461` parent and the four trajectories `557-true`, `557-null`, `563-true`, `563-null`, in that coordinate order. Require the immutable protocol, joint freeze and public execution digests; all 16 checkpoint digests and links, verified equal within-seed task trace and RNG prefixes, frozen embedding identity, and terminal models. Recover every non-token parameter at steps **71, 142, 213 and 284**. Never pool shuffles as independent datasets. The original experiment used trained continuations of a common random-initialization-lineage Transformer with pretrained WordPiece vocabulary and SST-2 DistilBERT supervision. The shared coordinate system makes subtraction interpretable as a local geometric description, not a guaranteed change in function.

For each step let T₁,N₁,T₂,N₂ be the four trained parameter vectors **minus the same parent**, respectively. For each shuffle form C = (T+N)/2 and D = T−N. Compute the norms of C and D, their within-shuffle cosine, the cross-shuffle cosines of C and D, and the following four components:

- G = (T₁+N₁+T₂+N₂)/4, grand displacement;
- S = (T₁+N₁−T₂−N₂)/4, shuffle component;
- A = (T₁−N₁+T₂−N₂)/4, shared half-contrast for the target;
- X = (T₁−N₁−T₂+N₂)/4, target-by-shuffle component.

Their squared norms sum to the mean squared distance of a trained arm from the parent. These are orthogonal **contrasts over the four conditions**, not necessarily orthogonal vectors in parameter space. Report each fraction of the total, the absolute and signed scales, and `1 − cosine(G,A)²`, the fraction of A's squared norm retained after removing its projection onto G. This last quantity is descriptive; do not actually modify a model. A is a response to the entire difference in optimization paths and need not be a pure semantic feature. Euclidean lengths depend on parameterization. Larger movement is not better accuracy.

Compute these summaries on the entire unfrozen network and on each disjoint group: position table; all LayerNorm affine tensors (including the classifier input norm and within-block norms); each of three encoder blocks **excluding** LayerNorm; classifier linear layers. Exclude the unchanged input embedding table. Use float64 arithmetic. Aggregate groups by summing inner products, not cosines. Recompute with a second implementation using only inter-arm distances and distances to the parent. Verify terminal states using separate safetensor bundles. No model forward call is needed.

## Decision rule before inspecting the displacements

Consider a separately locked future test of removing common changes **only** if all three conditions hold on the whole trained vector at the terminal step 284:

1. the cosine between D₁ and D₂ is ≥0.50 (at most 60° apart);
2. the squared norm of G is ≥25% of total mean squared displacement (a nontrivial shared component);
3. removing the projection of A on G would retain ≥75% of A's squared norm (at most 0.50 absolute cosine).

An undefined terminal direction fails the screen. The thresholds are heuristic engineering filters, not hypothesis tests. No earlier epoch or subset may substitute. Passing would only motivate a future study, not show improvement. Failure stops this proposed weight-edit branch; do not relax the rule, repin a parent or tune another synthetic template on these outcomes. The alternative is a training-only diagnostic on natural, non-generated sentences. No change to the release gate or nominee.

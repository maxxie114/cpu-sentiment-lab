# How strongly do the outer training folds separate linked inputs?

**Specification before the full-graph measurement.** This is a post hoc, label-free structural census. The historical fold sizes, one-direction purge design, inner component counts and earlier study conclusions are known. We are not testing a performance hypothesis. Use only the shared clean **training** roster: 6,047 distinct sentence roots followed by 60,163 distinct non-root inputs in original first-occurrence order. Reuse the original content-only reader and pre-fit roster receipts. Exclude generated edits. Do not open any gold array, per-example label, prediction, student or teacher output, checkpoint, development, internal evaluation or test file. Do not fit, score, tune or select a model. Never publish any input, index list, component list or per-sentence indicator.

## One fixed graph

Apply the existing PR64 inner grouping criterion to the **whole input roster before splitting**. Connect a complete input containing at least four content WordPieces to any other input in which it occurs as a contiguous sequence. Count an ordered shorter/longer relation once per input pair, even when repeated. Also connect distinct inputs with exactly equal token multisets, including counts and irrespective of length. Use all pairwise links for the latter relation when examining direct neighbors, so the arbitrary choice of star center does not change adjacency after removing rows. Check the equivalence of full components to PR64's compressed star representation and reproduce its star counts on each induced fit set. No edges for partial shared strings alone. Components use undirected connectivity; record containment direction separately. Verify the same relations with independent substring and trie searches, sorted token and count signatures, and independently reconstruct components by union-find and sparse graph traversal.

Report counts, largest sizes, singletons, rootless components, components with one or many roots, root pair counts, and components containing roots from several old hash folds. Distinguish all 6,047 original root identities from the 4,872 evaluated in historical folds 1–4. No historical fold-0 evaluation; its inputs can be vertices in the shared training roster.

## Historical cohorts and mutually exclusive categories

For each of folds 1–4 rebuild Q (omitted roots), X (non-roots whose complete ≥4-piece input occurs inside any Q), and F (all other inputs). Match exact ordered query and sorted fit membership digests to the prior fully purged commitments. Match induced F-only graph counts to PR66. Do not substitute an earlier partially blocked fit or confuse sorted membership with training order.

Classify every query by the strongest available relation to F:

1. **Direct:** at least one neighbor in F. Count the different types of retained edges, including reverse containment, with both root and non-root neighbors distinguished. A retained qualifying non-root contained in Q would contradict the purge; stop if any exists.
2. **Via other queries:** no direct neighbor in F, but a path to F remains after deleting X. Every intermediate vertex before the first fit row must be another omitted root. This path is not a training example.
3. **Removed bridge only:** disconnected from F after deleting X; still shares a component with F in the complete roster. Every such path needs at least one removed row. Report the subset with a two-edge path through one removed row. Do not interpret either category of indirect linkage as a surviving direct exposure.
4. **Separate:** no fit row in its full component.

Compare multi-source reachability with independently computed induced components. Also report how many evaluated roots share a component with another evaluated root, by same versus different historical fold, and the count of within- and cross-fold unordered pairs. Fold counts of rows excluded from different fits are incidences, not unique inputs.

## Two feasibility questions, no model run

**Keep old query membership.** Count the extra retained roots and non-roots that would have to leave F to withhold every full component touching Q. Verify no component crosses from Q to the reduced fit. This changes even the fit roster when Q is unchanged; the old scores are not estimates of the new study. It does not remove shared groups across historical query folds.

**Regroup before expansion.** Assign each entire component to exactly one of five new outer blocks. Sort components by decreasing number of roots, then decreasing row count, then increasing SHA-256 of ASCII `whole-component-v1:` followed by sorted zero-based row ordinals as little-endian int32, then minimum ordinal. Process root-bearing components first, assigning each to the block with the least (root count, row count, block number) in lexicographic order. Then assign rootless components by least (row count, root count, block number) using the same sorted order. Query only the assigned roots; fit on the complement of the entire block, including withholding that block's rootless components. This deliberately simple design can exclude rows that a query-only component purge need not remove. Report their number, not just the resulting balance. Check independently using a second implementation. No salt, threshold or block search.

Predefine *structural feasibility* as exactly one block for each input, each root queried once, five nonempty query and fit sets, zero full components and zero graph edges crossing blocks, and each block's root and total-row counts within 5% of one fifth of their respective totals. This is a design and accounting check, not evidence of class balance, training affordability or statistical independence. Similar phrases can arise by chance, and graph distance cannot establish tree, source review, author or label provenance. A new partition of reused training data is not fresh independent validation.

# Instance-contrastive transfer to the earlier pretext student

## Scope and conclusion
This is an **adaptive methodological robustness check**, not a replacement model or easier benchmark claim. It uses the same SST train roots and repeatedly reused SST dev, but starts from a separately randomly initialized, narrower 192-wide student. That student underwent unlabeled IMDb **train-text** pretraining, then SST training with cached pretrained DistilBERT supervision, and had already been selected as the expanded-E3 checkpoint on the repeatedly used historical train-internal set. It also uses pretrained WordPiece. It is not pretraining-free. Both continuation seeds use this same already-trained base; they are not independently initialized students.

No original SST, IMDb or Yelp test inputs or answers were opened. The previously fixed 256-wide seed-201 independent-evaluation nominee and published deployment recommendation remain unchanged. This weaker research checkpoint is not a substitute for the user's original goal.

## Matched results on the original repeatedly reused SST dev
| Continuation seed | Instance objective | Sham | Instance − sham |
|---|---:|---:|---:|
| 431 | 688/872 (78.90%) | 688/872 (78.90%) | 0.00 pp |
| 433 | 686/872 (78.67%) | 689/872 (79.01%) | −0.34 pp |

The predeclared mean instance-minus-sham difference is **−0.17 percentage points**, with descriptive normalized-sentence grouped bootstrap 95% interval **[−0.46,+0.11] pp**, conditional on these two continuation seeds and the repeatedly used dev set. The historical-internal rule nominated instance-431 before the new dev scoring; it does not replace seed201. Both arms execute the same two dropout passes and instance-contrastive graph (weight zero versus 0.1). Same-label other sentences can be false negatives. These adaptive findings do not establish a general effect or fresh held-out accuracy.

## Representation and compute
Post-hoc on the repeatedly used historical 864-root train-internal split, pooled class-centered variance effective rank was 9.207/9.080 for instance431/433 versus 8.385/8.363 for sham431/433; starting pretext base 8.329. This describes variance concentration; it does not prove useful information retention or predict generalization. Full code and results are `transfer_geometry.py` and `geometry.json`.

Recorded elapsed seconds (training plus internal scoring and bundle saving) were sham431 35.81, instance431 33.30, sham433 32.80, instance433 31.57. Cumulative process peak RSS at completion was 1592.30/1909.49/1909.49/1913.57 MiB, respectively; not per-arm allocation. Graphs/updates matched, but exact CPU cost equality was not profiled. All four final optimizer-state tensors exactly matched frozen model weights. Offline pre- and post-training test suites **98 passed**.

## Integrity and history
The earlier pretext archive is SHA256 `b48cc71f4e67286e7aebf7a3f9252f7428686b5e2ca41918848cc7ce68f8517c`; its frozen SST-trained model weights hash `b26f37200bac8b58eaec1896ccd4b3dd2552255832cd4ab55590d746d5530dd3`. The self-anchor was generated solely from historical train roots and matched across repeated deterministic passes; its safetensors SHA256 is `b8a5f4b4ca9ce8e65e3f5b2c65a4a5d7c09aeb1a748ebd788396aab45552b002`. The new freeze SHA256 is `2185468c0492f48d9d4ea21d6e0e80c19a9ca30ba2af04334e609ef31aa2b7e3`.

Before training, an independent review flagged checkpoint digest binding, entire seed201 bundle verification and checking inputs before the loader. These were corrected: every immutable checkpoint directory has external SHA256 metadata; full seed201 bundle and original freeze are pinned; the data directory is exact-whitelisted, hash-checked and rejects symlinks before data loading. Final independent review found no blocking defect. Exact recovery, all sixteen optimizer/RNG checkpoint states, all four model bundles, audit evidence, tests and this additive code are preserved. The source overlay is based on merged PR #20 `95f2f57f8b29b8be302999b1422df8433d944ac0`; inherited modules were checked byte-for-byte, but the local source is not a full PR20 checkout. Preserve previous releases and do not overwrite the repo with this old tree.

# SST local direction vs symmetric local context

Development-only, on merged main at `70796ddab652b19654f06e84d6118f91a12c8cd3` (PR #14); no SST/IMDb/Yelp test reads, no new test evaluated in this stage. The base is the prior **random-origin** high-confidence student (82.22% on repeatedly used SST dev), not a fresh scratch run, teacher inference, or a test-validated deployment candidate. Prior SST, IMDb and Yelp results are not compared as if measuring the same task.

## Locked intervention

Retain the same existing position-aware Transformer and same student initialization. In addition to plain rehearsal, add two equally sized token-local residual adapters before positional embeddings. For each token, collect immediate left/right neighbors at distances 1 and 2. Both branches see the center, normalized sum, and normalized contrast in each window; the signed arm sees the left-minus-right contrast, while the symmetric arm sees its coordinate-wise absolute value. At each distance the symmetric feature is invariant to swapping left and right. This is a contrast between **the sign available to this local submodule**, not a claim that the symmetric Transformer discards sentence order. Both use 98,368 extra parameters with identical dimensions; the final adapter layer is zero-initialized, so all arms start with the same output. Padding and special tokens are omitted from adapter neighborhoods. Current work is related to local receptive fields, not an implementation of a convolutional paper or a claimed replication of its results.

Three seeds (117/129/143), two epochs, same train-only root replay draw and genuine polarity-flip parent/child statements, same batch order within a seed, same backbone dropout RNG initialization, exact same objective. The anchor KL uses detached logits of the unchanged student on training roots only. Pair cross entropy and a positive-over-negative softplus margin supervise polarity flips. No new teacher, paid API, or dev-derived weights. Exact development and internal-root overlap exclusion follows the validated tree and root pipeline. The root anchor adds a stability constraint but may dampen large changes. The rehearsal arm lacks the extra adapter capacity; signed vs symmetric, not signed vs replay, is the size-matched comparison.

## Selection and analysis lock

Save every arm/seed final checkpoint, then choose one artifact on historical internal train-root holdback accuracy, then internal CE, then original arm and seed order. Do not use SST dev to choose an epoch, seed, arm, or hyperparameter. Score all fixed arms on original SST dev once after freeze; score negation and contrast word-pattern subsets using the pre-set regexes. Comparisons are paired by seed and independently bootstrapped over normalized exact-review clusters and seeds. Treat these as descriptive sensitivity intervals, not a fresh significance test. All seeds share a previously dev-screened starting student and the dev has been used repeatedly. If all arms fail to improve, do not recommend a new default. Reserve claims of improvement on unseen data for a later independently sourced and provenance-checked, selection-frozen evaluation.

## Reproduce offline training

From the branch checkout, with the verified old bundle and pinned train/dev-only files:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m cpu_sentiment.research_local_order fit \
  --data ../research-sst --tree-a ../research-trees/tree-a.txt --tree-b ../research-trees/tree-b.txt \
  --base ../research-run/sst-confidence/stratified-high-margin/bundle --out ../research-run/sst-local-order
```

Use the same arguments with `freeze` then `dev`. Each arm writes a resumable checkpoint every 16 steps (plus epoch end), and a completed arm is hash-verified and skipped. CPU-only, one torch thread. Train data, private local cache, optimizer states and per-example data are not distributed. No changes to older reports or artifacts.

The separately locked scope probe uses `python -m cpu_sentiment.research_scope_probe lock --order-out <run> --out <scope>` **before any dev scoring**. After `freeze`, use `score --order-out <run> --base <verified prior bundle> --out <scope>`. It evaluates only the locked nominee and identical-start incumbent. Two additional orthogonal low-cost comparisons are described in `SST_DISAGREEMENT_SAMPLING.md` and `SST_WEIGHT_PATH.md`; their training data and prediction caches are separate and they cannot alter the local-order nomination. See `SST_LOCAL_ORDER_PROVENANCE.md` for independent-source audit and why no unseen corpus score is claimed here.

Resume the whole suite after restarting the shell with `scripts/run_local_order_dev.sh PYTHON SST_TRAINVAL TREE_A TREE_B BASE_BUNDLE PRIOR_RUN UNLABELED OUT_ROOT`. It derives deterministic stage paths from `OUT_ROOT` (including `OUT_ROOT/sst-confidence`, the existing confidence report) and skips completed stages. Do not start the script while the exact fit/queue worker is still alive. Development markers are write-once: if interrupted between dev opening and report, diagnose before deciding how to preserve that partial stage; do not remove markers and retry silently.

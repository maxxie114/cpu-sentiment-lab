# Grouped student adapter: full grid implemented, synthetic validation only

**The code is ready for review. Real execution is blocked by storage.** The adapter implements the five PR72 outer blocks, two pristine starts and three treatments specified in the [engineering preflight](https://pub.hyperagent.com/api/published/pbf01MAW6YVH8_ANK1A37WMEE18MZV/sst-grouped-student-preflight-v1.zip). Nothing was fit or scored on SST. This package contains neither weights nor private examples. It is not a model release.

[Execution runbook](RUNBOOK.md) · [Protocol](protocol.json) · [Synthetic evidence](synthetic.json) · [Storage snapshot](admission.json) · [Unit tests](tests.log)

## What ran

| Check | Result |
|---|---|
| Original runtime and initialization | Two untrained 1,062,786-parameter starts, seeds 601 and 607, reproduced their original commitments. Runtime, CPU build and 73 PR27 modules matched. No real example was passed through them. |
| End-to-end artificial panel | 600 generated symbol sequences including 300 query roots, five blocks, 25 new synthetic cross-fits with two solvers, 30 small Transformers, 360 total optimizer steps, 90 closed reservations. |
| Interruption and recovery | Stopped after five complete arms. Reopened and verified the prefix before completing the other 25. Checked all 30 terminal model, optimizer, RNG and stream records. Tested 30 returned byte streams via in-memory pipes, not a remote private-storage service. |
| Joint scoring | Required all 30 state witnesses. Froze before evaluation. Two numerical implementations agreed on 1,800 synthetic decisions and 20,000 whole-component draws. |
| Independent full-size evaluation stress test | Artificial logits and answers at the exact 36,282-decision scale. Both implementations matched on 5,213 components, 20,000 resamples, both sets of 5,213 leave-one-component-out comparisons and the largest-group exclusion. No model inference was used in this test. |
| Negative cases | 17 end-to-end failures rejected, including a wrong optimizer step, clock overrun, altered completion evidence, wrong backup bytes, missing witnesses, a second writer, partial freeze and repeated stage calls. |
| Separate regression suite | 45 standard-library tests; 91 total tests with NumPy. The 17 end-to-end scenarios are separate, not counted again as unit tests. |

The small fixture uses an 8-wide, two-layer network with a 176-entry artificial vocabulary. It verifies the execution path rather than a score. It does **not** establish 33,120-step timing, real optimization behavior, target variation, future private backup availability or student performance. Separate full-size generated decisions test the statistics, not learning. Neither test uses development answers, official SST, IMDb or Yelp tests, prior pilot endpoints, teacher outputs or historical decision caches.

## Go / no-go

At the recorded read-only check, the filesystem had **1,053,839,360 bytes free**. The required initial allowance is **1,458,500,000 bytes**, so the shortfall was **404,660,640 bytes**. Staging allows 8,000,000 bytes for fresh targets and records. The full student check remains 1,450,500,000 bytes before arm one, including the billion-byte free reserve, all 30 terminal allowances, one bounded verification transfer and incidentals. Current free space must be remeasured at execution. No hypothetical reclaimed space was counted. `admit` returns 3 on a no-go, without creating a run.

Do not substitute a subset. A `fit` invocation may stop after a limited number of new **consecutive** complete arms for operational reasons, but `freeze` rejects an incomplete grid. Real admission requires the original environment, approved inputs, a separately verified deployment of this exact package and a bounded private recovery workflow. The archive contains no command to delete existing evidence. The real target, training, freeze, score and audit stages have **not** been run on private training rows.

## What changed relative to the earlier code

- `runtime.py` rebuilds the sorted whole-component complements and checks both local and global holdout identities. The shared teacher routine receives fresh fit-only data, never the outer prediction caches. It independently reconstructs fit feature counts and verifies rotation and solver checks. All targets must pass together.
- `students.py` uses the actual block index 0–4 in all shuffle and dropout streams. The setup reservation covers construction of batch and supervision traces. On restore it rederives masks, gold and learning-rate commitments and checks the RNG trace step by step. Weight and optimizer restoration delegates to the exact pinned helpers. Midpoints remain evidence only, not resumable checkpoints.
- `guard.py` and `execute.py` implement nonblocking writer locks, resource admission, immutable evidence, ordered transitions, streamed private-copy witnesses, a 30-state freeze and one-shot scoring and audit markers. A witness checks bytes against a state and binds a separate artifact-reference digest. It cannot prove the external service retained a file: the operator must independently verify custody. Preserve the private mapping, metadata and logs separately.
- `analysis.py` uses root-indexed arrays and direct component sampling. `independent.py` recomputes decisions with strict scalar comparison, stable log loss, multiplicity resampling, exact rational order statistics and disjoint prefix/suffix omission totals. It does not import `analysis.py`. The two calculations compare integer counts and an ordered draw digest exactly, and floating values to absolute tolerance 1e−12.

The original [PR27 source](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8300039993b851443c2954937e7c1fd6b98653f7) remains the execution base. WordPiece segmentation is inherited. Lexical supervision is training-only, not pretrained neural supervision. All future student predictions would be standalone. This within-training-corpus experiment cannot establish independent accuracy or qualify a checkpoint release.

### Development record

An initial runtime smoke check passed the five parent directories positionally in the wrong order. Digest verification rejected it before initialization. The adapter now binds them by name and a regression test covers that interface. The first toy execution passed; setup work was then brought wholly inside the timed reservation and additional corruption checks were added. A second toy run stopped in a test helper because `check` had not been imported. Its evidence was retained. After correcting the import, a fresh run passed all 17 fault checks. The final toy model identities matched the first run across all 30 arms. No failed run was promoted or overwritten. There was no real optimization attempt.

## Verification

From a clean extraction, **before any private operation**:

```sh
sha256sum -c SHA256SUMS
python -B verify_adapter.py
python -B -m unittest -q test_guards
# With NumPy:
python -B -m unittest -q test_guards test_analysis test_runtime
python -B test_analysis.py  # independent full-shape synthetic stress test
```

Optional public comparison against the six earlier packages:

```sh
python -B verify_adapter.py --preflight /path/to/PR76 --student /path/to/PR54/prefit \
  --lexical /path/to/PR63/prefit --pilot /path/to/PR64/prefit \
  --replication /path/to/PR66/prefit --structure /path/to/PR72
```

`synthetic.py --help` lists the additional pinned source directories for the live small-model fixture. Use the original environment and a new, isolated absolute `--fixture` path with a basename starting `toy-`. It does not accept a dataset, existing run, private targets or checkpoint argument. It writes small synthetic private evidence; keep that directory outside the repository. `verify_adapter.py` authenticates and tests the supplied summary, not reconstruction of hidden data. Standard-library checks are not a substitute for the end-to-end fixture. Full operator requirements and the exact sequence of independent digest handoffs are in [RUNBOOK.md](RUNBOOK.md).

Public references: [PR53 reader](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip) · [PR54 student](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip) · [PR63 lexical](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip) · [PR64 pilot](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) · [PR66 replication](https://pub.hyperagent.com/api/published/pbf01MAW2M3SN_0PK1A3ADK6YQ4S49/sst-nested-replication-prefit-v1.zip) · [PR71 reader](https://pub.hyperagent.com/api/published/pbf01MAW5DQWV_YSTMJ6EQN7B4WAXB/sst-training-pair-novelty-v1.zip) · [PR72 structure](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip) · [PR76 preflight](https://pub.hyperagent.com/api/published/pbf01MAW6YVH8_ANK1A37WMEE18MZV/sst-grouped-student-preflight-v1.zip).

Suggested destination: `experiments/training_grouped_student_adapter_v1/`.

# Grouped Transformer preflight: valid rosters, insufficient disk

**Do not launch.** The full comparison can be scheduled on the five fixed PR72 blocks with 25 component-excluded teacher rosters. All 40 distinct training passes were reproduced two ways. Storage failed the admission check. The operator read only training content, structural commitments, source code and design metadata. It built **zero models**, performed **zero training updates** and made **zero predictions**. There is no new accuracy result.

[Proposed design](DESIGN.md) · [Machine-readable preflight](preflight.json) · [Workload totals](workload.json) · [Portable verifier](verify_preflight.py) · [Tests](tests.log)

## What is ready, and what is not

| Check | Status | Evidence |
|---|---|---|
| Five outer blocks | Passed | Both PR72 assignment algorithms agreed. All five sorted complements and ordered query digests matched. |
| 25 inner partitions | Passed | Rebuilding each fit graph independently matched restriction of the full graph. No component or qualifying edge crossed a teacher's fit/receiver boundary. |
| 30-arm schedule | Passed as a design | Five blocks × starts 601 and 607 × aligned, rotated and ordinary. All 40 epoch orders checked against an alternate implementation. |
| Start identities | Reference only | The original start commitments match across PR54, PR64 and PR66. The live tensors were **not** instantiated or compared. |
| Rotation | Structurally possible | At least 52,368 movable positions in each fit for any binary labeling. This does not verify different predicted probabilities or their displacement. |
| Time and memory | Historical screen only | A scaled earlier synthetic probe passes the reference calculation. No current training benchmark or peak training-memory claim. |
| Space | **Blocked** | 1,067,802,624 bytes free at the recorded snapshot; 1,458,500,000 required initially under the proposed staged check. |
| Launch and scoring | **Not provided** | This archive is not a trainer or authorization. Actual targets, label-based control maps, initial states, optimizer state checks and outcome code require a separate execution lock. |

## Five complements and their inner holdouts

An outer block withholds 13,242 inputs, including its assigned groups that contain no complete sentence. A student trains only on the other 52,968 inputs. For each block, five fresh lexical learners would each predict the inputs in one held inner group, having fit on the other four. Each outer fit input receives exactly one target. A **slot** is the position within one sorted complement. A **global ordinal** is the position in the full 66,210-input training roster. The two coordinate systems have separate commitments.

| Outer block | Query roots | Fit roots | Fit components | Largest fit group (rows) | Roots per inner holdout |
|---|---:|---:|---:|---:|---:|
| 0 | 1,210 | 4,837 | 15,492 | 609 | 946–991 |
| 1 | 1,209 | 4,838 | 15,236 | 4,386 | 951–1,027 |
| 2 | 1,210 | 4,837 | 15,220 | 4,386 | 934–1,062 |
| 3 | 1,209 | 4,838 | 15,228 | 4,386 | 923–1,049 |
| 4 | 1,209 | 4,838 | 15,232 | 4,386 | 915–1,064 |

All five inner allocations have receiving sizes **10,594 / 10,594 / 10,594 / 10,593 / 10,593**. The corresponding teacher fit sizes are 42,374 or 42,375. Across the 25 teachers the plan contains 1,059,360 fit-row occurrences and 264,840 receiving slots. These are not unique corpus sizes. Every full component, singleton and graph edge occurs in exactly four outer complements. The largest 4,386-row component is held out by block 0 and remains intact in each of the other four fits. Equal row counts do not imply equal difficulty or balanced labels.

The operator used PR64's two relation enumerations and graph algorithms on each complement. Separately it restricted the full graph, remapped ordinals to fit slots and reallocated whole components using a priority queue. Every teacher's held and fit hashes and every local assignment agreed. Each held row is outside its teacher's fit, and no outer query is in either teacher set. No real teacher has produced a target yet.

## What the rotation check can establish without gold labels

Before splitting by fit label, pool rows by inner fold, root status and exact content length. A singleton cannot move. Two rows may become two singletons under binary labels. A pool of three or more can lose at most one movable row to a singleton. This gives bounds on the number of slots that the fixed half-rotation can permute under **any** binary labels.

| Block | Pools | Size one | Size two | Minimum movable | Maximum movable |
|---|---:|---:|---:|---:|---:|
| 0 | 558 | 32 | 31 | 52,379 | 52,936 |
| 1 | 565 | 43 | 35 | 52,368 | 52,925 |
| 2 | 560 | 39 | 24 | 52,384 | 52,929 |
| 3 | 558 | 38 | 27 | 52,383 | 52,930 |
| 4 | 561 | 38 | 20 | 52,387 | 52,930 |

The lowest lower bound is 98.87% of 52,968. A moved row can receive the *same* probability. The later manipulation check therefore still requires at least 42,375 actual changes greater than 0.00001 **and** a mean absolute shift strictly greater than 0.03 in each block. No reroll or block selection.

## Optimizer schedule: the short batch is not necessarily last

Each pass is **275 × 192 + 168 = 52,968** rows, or 276 updates. The length-sorted pools are partitioned first, then the list of batches is shuffled. The single short batch can occur anywhere within its pass. The table records one-based optimizer steps and padded input positions over four passes per start. All three treatments in a triplet share these commitments.

| Block | Start | Short-batch steps, passes 1 / 2 / 3 / 4 | Padded positions per arm |
|---|---:|---|---:|
| 0 | 601 | 96 / 539 / 628 / 1004 | 3,325,272 |
| 0 | 607 | 156 / 426 / 699 / 976 | 3,324,408 |
| 1 | 601 | 190 / 535 / 577 / 984 | 3,325,896 |
| 1 | 607 | 63 / 394 / 742 / 846 | 3,328,896 |
| 2 | 601 | 227 / 540 / 665 / 884 | 3,322,896 |
| 2 | 607 | 80 / 442 / 696 / 858 | 3,333,264 |
| 3 | 601 | 17 / 299 / 697 / 935 | 3,317,424 |
| 3 | 607 | 231 / 354 / 720 / 1032 | 3,315,672 |
| 4 | 601 | 91 / 546 / 667 / 1003 | 3,318,072 |
| 4 | 607 | 11 / 469 / 781 / 879 | 3,321,552 |

Pass boundaries are 276, 552, 828 and 1,104. The record at 552 is a trace digest, **not** a resumable midpoint. The only saved recovery state per arm is terminal, at 1,104. The zero-based warmup has 88 updates. Both updates 88 and 89 in one-based numbering use 0.002; the final rate is 0.0004. The complete grid would consume 33,120 optimizer updates, 6,356,160 training-row occurrences and 99,700,056 padded positions, including 84,319,008 nonpadding positions (15.43% padding). The three methods each have 12,094 eventual evaluation decisions. This is 36,282 planned decisions, not 36,282 independent sentences.

## Storage and timing: two separate gates

At the recorded snapshot the post-target guard alone was **382,697,376 bytes short**. The original guard remains in force: 1,000,000,000 free reserve + 32,000,000 incidentals + 13,500,000 for one sequential verification transfer + 30 × 13,500,000 terminal allowances = **1,450,500,000 bytes** before the first student. The new design adds **8,000,000 bytes only at the earlier teacher-admission step**, making the initial shortfall **390,697,376 bytes**. The staging check avoids assuming the same bytes remain available after creating the teacher outputs. It is an engineering proposal, not a change to the previous experiment.

Two float64 margin arrays per teacher need 4,237,440 raw bytes in total, or approximately 4,300,800 with 128-byte headers and allocation in 4 KiB blocks. Eight MB leaves room for records and allocation overhead. Stop if the actual staging budget is exceeded. Recheck free bytes after staging and before every student. Only a verified complete prefix reduces the number of outstanding terminal allowances. Do not count filenames or projected reclamation. A single-transfer allowance does not cover accumulating verification copies. The execution plan must show how private round trips stay bounded without relying on unauthorized deletion.

The earlier [PR64 synthetic probe](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip) reported 53.989 seconds per 1,188 updates, 616.41 MiB peak RSS and 12,927,960 bytes for a synthetic state. Scaling by step count to 1,104 gives 50.171 seconds per arm, about 25.1 minutes for the **student update loops alone**. The reference padded checks are 87.257 seconds per arm and 47.628 per two-pass segment, below 180 and 90 seconds respectively. These are extrapolations from older synthetic batch shapes, not a forecast of total elapsed time. They exclude teachers, initialization, recovery verification, freezes, evaluation and auditing. The 5,400-second sum of arm caps is also not an end-to-end deadline. The content-only compiler itself used about 315.53 MiB peak RSS, not the anticipated training footprint.

## Engineering review of the historical source

These are adaptation requirements, not errors in the earlier four-fold result. Source locations refer to the pinned packages below.

1. **Replace membership construction, not just the fold count.** PR66 `nr-code/replicate.py:23–76` binds old folds 1–4, residual phrase drops, old matched slot order and a 24-arm inventory. Its historical protocol is not executable on these blocks. PR54 `span-net/net_core.py:36–64` constructs label-matched exchanges. Here ordered slot identity comes directly from the ascending PR72 complement. Do not reuse old teachers or students.
2. **Use actual block and start in every stream.** The pilot-only helper `nested-student/transfer.py:66–71` generates a target trace with block 0. PR66 `replicate.py:113–139` already uses the actual block. Use that latter approach throughout. Compare schedule, masks, label, stochastic and supervision commitments; bind the new slot hash to every arm. Check pristine tensors and exact Torch runtime at execution, not here.
3. **Verify before crediting capacity.** PR66 `replicate.py:99–101,140–164` counts saved filenames in its admission function and separately inspects a completed prefix in the queue. A future adapter must validate the entire prefix and reject partial or stray state directories before taking storage credit. PR54 `net_study.py:44–99` defines the reservation and payload checks. Three windows share a 180-second cap; the third cannot automatically claim another 90 seconds. The portable ledger here is a synthetic policy checker, not a substitute for validating real files.
4. **Replace both evaluation paths.** PR66 `nr-code/rep_eval.py:12–79` uses fixed-size, fold-stratified root draws and a four-fold audit. Change both the estimator and the independent audit. Use the full-component plan in [DESIGN.md](DESIGN.md) with paired starts, actual sampled denominators, the 121-net threshold, both starts, no worse pooled loss and four positive blocks per control. No use of earlier pilot outputs to fill the fifth block.
5. **Compatibility failure retained.** The first source-only check expected a top-level `seeds` array in PR64. That parent actually stores its two starts in `plans` and `initial`. The [compatibility note](compatibility.log) records the error. The final checker compares PR64's keys with PR54/66's seed lists and all three initial-state commitments. No protected data or real run was involved in the failed check.

## Verification and sources

```sh
sha256sum -c SHA256SUMS
python -B verify_preflight.py
python -B -m unittest -v test_contracts test_preflight
# With NumPy installed, add the synthetic local/global index checks:
python -B -m unittest -v test_contracts test_preflight test_operator
# Optional: supply all five extracted parent directories together.
python -B verify_preflight.py --student /path/to/PR54/prefit --lexical /path/to/PR63/prefit \
  --pilot /path/to/PR64/prefit --replication /path/to/PR66/prefit --structure /path/to/PR72
```

Public references: [PR54 student](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip), [PR63 lexical](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip), [PR64 pilot](https://pub.hyperagent.com/api/published/pbf01MAW1XKD4_F27610GM1F834841/sst-nested-student-prefit-v1.zip), [PR66 replication](https://pub.hyperagent.com/api/published/pbf01MAW2M3SN_0PK1A3ADK6YQ4S49/sst-nested-replication-prefit-v1.zip), [PR72 partition](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip). The optional check validates their protocol and source pins, including syntax-tree equality of the two schedule functions. The content reader comes from the [PR71 source package](https://pub.hyperagent.com/api/published/pbf01MAW5DQWV_YSTMJ6EQN7B4WAXB/sst-training-pair-novelty-v1.zip).

`build_rosters.py` is an offline operator for approved training content only. It requires the original package environment and private content inputs; see `--help`. It reads only the root-index, token and length arrays from the original cache, not gold, teacher outputs, model states, old predictions or development/test inputs. The public checker validates arithmetic, commitments and 20 table rows; it cannot independently reconstruct private membership or prove actual model behavior. The live Torch build and pristine tensor checks intentionally remain outstanding. The compiler checks pinned source digests, all 73 pinned PR27 module hashes, eight installed package versions, host metadata and the NumPy build; no Torch import. No contents, tokens, per-example assignments, weights, credentials or private paths are distributed. Suggested location: `experiments/training_grouped_student_preflight_v1/`.

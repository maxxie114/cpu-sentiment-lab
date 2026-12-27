# Training phrase exposure | compact Transformer pre-fit protocol

Does the apparent advantage of retaining labeled phrases found inside a query sentence survive a change from a linear probe to a Transformer? This is a **validation-method study on training data**, not a new SST score. It never reads original development or test data, historical internal roots, teacher features or previously trained models. Both policies inherit a pretrained WordPiece vocabulary but learn every student parameter from random initialization.

Each matched policy pair holds label sequence, example length, padding, number of training examples, initialization and randomness fixed. Slots not involved in the 40,364 matched phrase exchanges across the five folds keep identical examples. Both conditions omit the query roots; `placebo` retains matching phrases, `matched_block` removes the matched ones. Six unmatched fold–phrase exposures remain even under blocking. This controls several differences but not lexical coverage, topic or the independent contribution of closely related reviews. The [design](span-net/DESIGN.md) specifies the exact comparison and limits on interpretation.

## Verify before fit

```sh
sha256sum -c SHA256SUMS
python -B verify_span_net_lock.py
# Optional: point at the extracted training-span audit directory
python -B verify_span_net_lock.py --prior /path/to/training_span_audit_v1
```

The checker uses the standard library. It checks the archived sources, record pins, trial size, allocation and two random starts. The optional external check matches every fit-index digest to the [previous sparse study](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip), SHA-256 `7372a527156f9d9b95084adee078076757aeb2f2f16606a1609122f3eead3907`.

For **22 offline tests**, use the pinned CPU dependencies in `protocol.json`. Put the absolute [PR27 `src` directory](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), the [fresh study and tests](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) directory, and the previous training-span audit directory on `PYTHONPATH`. Set CPU library thread limits to two. Run `python -B -m pytest -q -p no:cacheprovider span-net`. Synthetic fixtures test query-label isolation, exact matching, paired dropout, interrupted reconstruction, missing receipts, a complete mock 20-model joint freeze and one-shot omitted-root scoring. The pilot uses randomized data in the shapes of genuine *training* batches; its 1,058.62 s update-only projection and 570.21 MiB peak are machine-specific. The storage guard uses a more conservative 13.5 MB limit per full state than the pilot estimate.

## Operator sequence

`net_study.py lock` creates this local protocol and does not fit a study model. `fit --limit K` fits only the next K incomplete models in order, under the pinned ZIP and protocol, with time-ledger carry. Verify the entire matched queue and use `freeze` before any query prediction. Then `net_eval.py score` once and `net_eval.py audit` with the receipt digest. See each script's `--help`. Require the exact privately preserved training cache, a new directory and an exclusive CPU writer. Preserve interruptions; do not repeat completed evaluations. No private text, token vectors, data indices, learned weights or storage references are distributed here. Suggested integration: `experiments/training_span_transformer_v1/prefit/`. Do not modify earlier studies.

## Pre-fit arithmetic correction

The first local package check, before any real fit or publication, rejected a total projection that counted both policies but only one of the two seeds (529.31 s). The same 48 timing measurements imply 1,058.62 s across all 23,776 updates. The maximum per-arm projection, protocol budgets, folds, models and evaluation design did not change. The original local draft was preserved, the pilot multiplier and total were corrected, and a separate protocol was bound and rechecked before launch. The trainer also rejects drift in this total.

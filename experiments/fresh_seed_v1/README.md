# Fresh-seed SST study: teacher cache audit and pre-fit protocol

**Status: preparation complete; 0 of 9 study arms fitted.** This package is for code review. It has no model weights, cached targets, dataset rows or new accuracy result. It does not replace prior frozen results, deployment advice or a planned independent-evaluation nominee.

## What changed in the teacher targets?

The selected training-only edits altered the teacher's top class in **26 of 8,534 pairs (0.305%)**: 18 negative-to-positive and eight positive-to-negative. These 26 changes came from 23 witnessing training trees. No edited example has a human label. This is neither a student score nor a measure of human agreement.

For a student, the unmodified teacher logits are not the actual training targets. Although all 8,534 pairs had different raw logits, **8,086 pairs (94.75%) had exactly identical two-class soft targets** after the specified ±5 margin cap and temperature 2.5. The median absolute probability change was zero. Among all pairs, the mean absolute change was 0.00248, or 0.248 percentage points. The edited token's median projected cosine distance was 0.14175 at teacher layer 3 and 0.01645 at layer 6. The CLS medians were only 0.00407 and 0.00142. See [signal diagnostic](evidence/signal.json) and [analysis code](evidence/target_signal.py).

This is primarily a test of learning from different inputs and contextual targets while keeping most class distributions stable, **not** a large influx of new classification labels. Similar targets can be useful for consistency; these observations do not establish a benefit. No pair was removed or selected using these measurements. The descriptive signal diagnostic was written after generating the protocol. It does not alter the fitting code or primary contrast.

## What was verified?

- [Cache summary](evidence/summary.json): 66,215 clean rows and 8,534 edits, 37 shards, 444,995,552 bytes of private arrays. A local frozen SST-2 DistilBERT supplied logits and projected features. One batch per shard was re-scored, totaling **1,184 rows**; sampled logits and contextual features matched bitwise. This is an implementation repeat, not an independent teacher.
- [Read-only audit](evidence/mapping-audit.json): all **74,749** inputs retokenized; 1,066,211 unpadded token positions checked; no held token match. Five same-label clean-input collision groups were retained; none were sources for the edits or the root-only phase. Exact exclusions are not a guarantee of review independence. The original test sets stayed sealed.
- The cache writer recorded **465.78 wall seconds**, **846.76 process CPU seconds**, **1,444.46 MiB** peak cumulative RSS, using two CPU threads. Some unit tests ran concurrently, so this is not an isolated benchmark. Read-only audit: 20.28 wall seconds. Protocol derivation including source/runtime checks, plan reconstruction and untrained initialization hashes: 6.38 wall seconds. No study student saw a training input in a forward or backward pass. Prior synthetic timings are not full-run measurements.
- [70 study tests](evidence/fresh-tests.log) and [287 total offline tests](evidence/combined-tests.log) passed. Total includes the earlier full-root overlay and the 70 new tests; it is not additive. The synthetic two-block miniature resumed with identical weights, optimizer moments and CPU RNG before, at and after the phase change. The integration fixture has **toy inputs and tiny models**; it checks interrupted segments, arm order and an all-nine freeze. It does not establish full-scale training speed or convergence. A prior test used exact equality for two algebraically equivalent warmup computations differing by one floating-point ULP; only that tolerance was corrected. No schedule was changed.

## Review and reproduce

Read [the design and caveats](study/DESIGN.md), [protocol](protocol.json), [input lock](evidence/lock.json) and [target manifest](evidence/manifest.json). The protocol fixes the initialization, source, teacher and cache identities, 33 per-pass digests, ordering, optimizer budget and final-only endpoints. Metadata pins:

| File | SHA-256 |
|---|---|
| `protocol.json` | `7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920` |
| `evidence/lock.json` | `a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d` |
| `evidence/manifest.json` | `c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a` |

To integrate this review bundle separately from the completed full-root PR, use a new directory such as `experiments/fresh_seed_v1/` with this structure intact. Do not overwrite existing files. There is no package installation or automatic execution. `study/` provides plain Python modules; invoke the tests explicitly because the project's top-level pytest `testpaths` is `tests`.

```sh
# From the extracted review bundle; PR27 points to the exact historical source tree.
sha256sum -c SHA256SUMS
export PYTHONPATH="$PR27/src:$PWD/study" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -m pytest -q -p no:cacheprovider study
```

The combined test also used the previously delivered full-root additions. For an exact cache/fit reconstruction the dependency tree must instead be the unmodified PR27 `src` at `8300039993b851443c2954937e7c1fd6b98653f7`. The [input lock](evidence/lock.json) enumerates the 73 module hashes and actual CPU runtime, including PyArrow 19.0.1. A later checkout with more modules fails this check by design. `frozen_cache.py` writes private arrays only to a dedicated output; `audit_derived.py` checks an authorized private cache. These steps require original private/approved assets, not included here. A new build has its own timing record; do not substitute a regenerated summary for the original.

`study.py protocol` derives the pre-fit protocol, not a model. The training entry point requires an operator-supplied verified archive copy, its digest, the protocol digest and the private cache pin. It accepts only the next arm in order and checks all prior completions. A digest is a byte-integrity check, not a trusted timestamp or proof of publication. `paired_analysis.py` is a post-freeze calculation module only; a later inference stage must separately enforce freeze integrity and ordered row bindings. No public release, GitHub mutation or automatic model selection is part of this bundle.

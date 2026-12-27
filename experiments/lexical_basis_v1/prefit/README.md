# Zero-start lexical sharing | source and pre-fit record

Can a small Transformer use the structure of a pretrained teacher's input vocabulary **during training** without carrying a second model at inference? This [prospective design](lexical-basis/DESIGN.md) trains an auxiliary linear map starting at zero. The effective embedding lookup starts at the same random state for both treatments. Its final correction is folded into the original student table before any query scoring. The rotation control uses exactly the same frozen row vectors but reassigns them within fit-frequency and continuation classes. All methods train on the same fully purged fold-0 membership, with earlier fixed unweighted predictions as a secondary baseline.

**Not an independent validation.** The pretrained SST-2 DistilBERT teacher was task-adapted and may encode the very training roots used as queries. There is no teacher sentence inference or per-query label use for training, but this is still transfer of pretrained knowledge, not a teacher-free result. Past fold outcomes were known when designing the intervention. The original tests and development files remain closed.

## Verification

```sh
sha256sum -c SHA256SUMS
python -B verify_basis_lock.py
# Optional external checks
python -B verify_basis_lock.py --family /path/to/PR58/protocol.json \
  --previous /path/to/PR55/evidence --sparse /path/to/PR53/aggregate.json
```

The verifier is standard library only. For the **26 synthetic CPU tests**, use the Python packages pinned in `protocol.json`. Put absolute directories on `PYTHONPATH` for [PR27 `src`](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7/src), the [fresh helpers and tests](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip), [PR53](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip), [PR54 `span-net`](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip), and [PR58 `family-weight`](https://pub.hyperagent.com/api/published/pbf01MAW04538_ZEN43PSBQ2QYFEEG/sst-family-weight-prefit-v1.zip). Limit CPU libraries to two threads. Run `python -B -m pytest -q -p no:cacheprovider lexical-basis`. Tests include a cross-token gradient, zero-start identity, full merge, checkpoint restoration and the guarantee that only four newly folded, ordinary students get scoring calls. [PR55 parent evidence](https://pub.hyperagent.com/api/published/pbf01MAVZEN2M_PQ6QX77HM9MV21KR/sst-training-span-transformer-results-v1.zip).

`design_input.md` sets the initial feasibility boundary. `pilot.py` uses random token IDs, labels and disposable weights to measure 64 shapes drawn from fit batch widths. The synthetic projection was 53.76 seconds per arm; it does not include all overhead and is not a promise. No real outcomes appear here. The [pinned design](lexical-basis/DESIGN.md) specifies the comparison and advancement criteria before fitting. Operators with authorized prior files use `lb.py lock`, `lb.py fit --limit 4` and `lb.py freeze`, then `lb_eval.py score` once and `lb_eval.py audit` with the receipt. Follow `--help` for exact arguments; start with an empty workspace and an exclusive CPU writer. Never run the earlier controls again. `lb_eval.py` adapts the checked PR58 scorer, with different arms, decision rule, draw seed and folded-model reconstruction. The trainer reuses prior serialization, timing and scheduling helpers but not the family-weight intervention.

This package contains no learned tensors, vocabulary strings, per-row inputs or outputs, private paths or recovery identifiers. Suggested additive location: `experiments/lexical_basis_v1/prefit/`.

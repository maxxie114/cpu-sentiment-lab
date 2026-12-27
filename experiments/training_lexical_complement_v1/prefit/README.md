# Lexical complementarity | prospective training-fold study

**Question:** does an ordered-bigram learner supply information the compact student misses? Test an equal probability average with the existing student, compared with the same student alone. Keep the unscaled lexical model and its corresponding average as controls. The probability averages are diagnostics, not proposed deployments, not student scores, and not evidence of meeting the independent release threshold. See the [fixed design](nb-complement/DESIGN.md).

All five original training folds have exact PR55 matched student memberships. A second set of lexical fits removes even the six unmatched training-phrase incidences. This leaves nine distinct rosters, not ten, because fold zero coincides. All 18 new sparse fits must be sealed before tabulating the outcomes. Students are never rerun. The earlier roster uses pretrained WordPiece segmentation; neither lexical learner nor the ten compact students require a neural teacher. No official development or test material or older internal evaluation set is used. The audit has no evaluation-data dependency outside these original training folds.

### Check the protocol

```sh
sha256sum -c SHA256SUMS
python -B verify_lexical_lock.py
# Optional: compare earlier extractions
python -B verify_lexical_lock.py --sparse /path/to/PR53 --previous /path/to/PR55/evidence
```

The public checker uses the standard library. With the recorded Python packages, pytest and the absolute [PR53 directory](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip) on `PYTHONPATH`, use `python -B -m pytest -q -p no:cacheprovider nb-complement`. There are 21 synthetic tests including solver agreement, ties, absent terms, paired resampling, failure injection and reuse of committed results. [Student parent evidence](https://pub.hyperagent.com/api/published/pbf01MAVZEN2M_PQ6QX77HM9MV21KR/sst-training-span-transformer-results-v1.zip). This is an additive analysis over already fixed PR27 inputs.

### Authorized private operator only

Use an exclusive two-thread CPU writer and a fresh output directory. `nb_trial.py lock` authenticates inputs and emits this protocol. `nb_trial.py fit` requires pinned protocol and published ZIP, solves both methods on each distinct roster and freezes the out-of-fold margins. `analyze.py score` and `analyze.py audit` require the freeze, and the latter takes the scoring receipt. See `--help`. The recorded runtime pins the reference run; no test of a different release should overwrite it. Do not rerun earlier student models. No corpus rows, per-row labels, model bytes, predicted margins or storage keys are distributed. Suggested location: `experiments/training_lexical_complement_v1/prefit/`.

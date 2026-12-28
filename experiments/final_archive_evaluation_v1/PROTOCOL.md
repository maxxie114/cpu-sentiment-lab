# Final archival evaluation (evaluation only)

Authorized after research was stopped: evaluate all 30 archived PR77 endpoints;
use Codex if Hyperagent cannot do this economically. The premium Hyperagent
thread was stopped. This run uses the local ARM64 CPU, two threads, no training,
no model API, no teacher fitting, and no purchases.

This is a **separate archival evaluation**, not completion of the original
private run's recovery/witness protocol. The original host and its complete
private cache are unavailable. No original witness or checkpoint is fabricated.

Before inference, reconstruct the PR27 clean rows from checksum-pinned public
SST inputs. Verify the original text/label/order commitment and root order,
original vocabulary, two independently reconstructed containment graphs,
whole-component block assignment, and original preflight query/fit/group hashes.
Development data is used solely by the inherited exclusion preprocessing.
Do not fetch or evaluate any official test split. Verify every archived file and
model tensor digest before any endpoint runs. Write a fresh all-model freeze.

Score each endpoint exactly once on its original withheld training-root block.
Use the archived custom Student class, strict Safetensors loading, eval mode,
CPU float32, deterministic algorithms, batch size 128, and original query order.
Preserve PyTorch's default MHA fastpath, as does the original CPU utility.
Argmax ties choose class zero. Keep logits and row-level labels private.
A score-start marker refuses a second invocation even after partial failure.

Run the unchanged original analysis and independent audit against the stored
predictions: 20,000 whole-component bootstrap draws, seed 20270115, original
contrasts, loss calculations and success gate. No outcome-based checkpoint
selection or changes to analysis. Publish all 30 results, including failures.
These are component-held-out cross-validation results on SST training roots,
not official SST test accuracy and not comparable to the separate IMDb score.

Runtime changes are disclosed: ARM64 Linux and torch 2.5.1 instead of the
original x86 CPU build. Model tensors are unchanged; bitwise equality of
floating-point predictions across those platforms is not asserted.

## Reproduction

Use Python 3.9 and dependencies recorded in results/runtime.txt. Extract the
published final weights archive into WORK/weights. Extract src and configs
from commit 8300039993b851443c2954937e7c1fd6b98653f7 into WORK/pr27.
Use that revision's scratch_data.prepare to fetch WORK/data (train and dev
exclusion files only). Keep WORK private and outside git.

```sh
python evaluate_archive.py prepare --work WORK
python evaluate_archive.py score --work WORK
python evaluate_archive.py audit --work WORK
```

Stop on any failed identity check. Audit may re-read saved predictions; it
never reruns inference. Historical UNEVALUATED labels describe archive-time
status and are not rewritten to suggest results existed then.

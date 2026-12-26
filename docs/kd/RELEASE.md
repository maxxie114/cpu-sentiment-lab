# Using the student bundles offline

The KD and matched CE ZIPs each contain `model.safetensors`, `vocab.json`, `model.json`, the selected-checkpoint freeze, teacher provenance, model and data cards, and evaluation results. No teacher weights, dataset rows, or per-row logits are included. The `kind: scratch_plus_v1` field deliberately preserves compatibility with the existing inference loader; `distillation.version: 1` distinguishes the training metadata. A zero `alpha` denotes the matched CE control.

1. Verify the three ZIPs against `SHA256SUMS.txt` and extract them.
2. From the source archive, install the CPU-only dependencies in a virtual environment using the setup in the repository README.
3. Run chat with the extracted model directory, which should contain `model.safetensors` directly:

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m cpu_sentiment.cli --threads 2 chat --model /path/to/bundle --text 'The cast was excellent.'
```

You can run `scripts/verify_kd_release.sh /path/to/downloads` from the source to check ZIPs, frozen model file hashes, and one positive and one negative chat probe against each student. The source archive includes the complete results and validation plots; install/setup is the only step that needs dependencies from outside the archive.

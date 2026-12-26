# Executed experiment commands

Workspace: repository directory `cpu-sentiment-lab/`; downloads, virtualenv, internal optimizer snapshots, and working ZIPs were kept in sibling `sentiment-work/`. Setup commands were run from the parent workspace:

```bash
python -m venv sentiment-work/venv
sentiment-work/venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1'
sentiment-work/venv/bin/python -m pip install 'numpy==2.0.2' 'scikit-learn==1.6.1' 'transformers==4.48.3' 'tokenizers==0.21.0' 'safetensors==0.5.3' 'pytest==8.3.5' 'setuptools==75.8.2' 'wheel==0.45.1'
sentiment-work/venv/bin/python -m pip install --no-deps --no-build-isolation -e ./cpu-sentiment-lab
sentiment-work/venv/bin/python -m pip freeze --exclude-editable | sort
```

The initial download used `curl -fLsS --max-time` with the original Stanford endpoints from the data card. When these failed, the six pinned Harvard mirror files and three pinned BERT files were fetched using `curl -fLsS`, then checked using `sha256sum`. The package's `prepare` command verified the same inputs, and can download and verify them from a clean workspace. Exact URLs, revisions and expected hashes are constants in `src/cpu_sentiment/data.py`.

```bash
source sentiment-work/venv/bin/activate
sentiment prepare --data sentiment-work/sst --bert sentiment-work/bert --audit cpu-sentiment-lab/reports/train-dev-audit.json
for kind in scratch pretrained; do
  if [ "$kind" = scratch ]; then lr=.002; init=(); else lr=.0005; init=(--bert sentiment-work/bert); fi
  for threads in 1 2; do
    sentiment --threads "$threads" train --kind "$kind" "${init[@]}" \
      --data sentiment-work/sst --out "sentiment-work/runs/bench-$kind-$threads" \
      --lr "$lr" --max-len 48 --batch 64 --epochs 1 --benchmark-steps 24
  done
done
cd cpu-sentiment-lab
./scripts/run_study.sh pilot-scratch ../sentiment-work
./scripts/run_study.sh pilot-pretrained ../sentiment-work
./scripts/run_study.sh replicate ../sentiment-work
python -m pip check
python -m pytest -q
./scripts/run_study.sh freeze ../sentiment-work
./scripts/run_study.sh evaluate ../sentiment-work
```

The shell trace `study.log` expands each actual candidate command. `holdout.log` traces freezing and evaluation; `tests.txt` contains the actual local test output. The wheel versions are recorded in `environment-freeze.txt`. Package generation and clean extracted-artifact smoke commands are listed in `packaging.txt`.

Additional verification: `python -m pip install --no-index -r cpu-sentiment-lab/requirements.txt` verified that the pinned list matched the installed CPU environment. A clean `sentiment prepare --data sentiment-work/download-validation/sst --bert sentiment-work/download-validation/bert --audit sentiment-work/download-validation/train-dev-audit.json` fetched all files independently; the new train/dev audit was byte-identical to the original, checked in Python (`Path.read_bytes()`) because `cmp` was unavailable. The synthetic offline tests were rerun after adding an end-to-end freeze/tamper/holdout test. No extra real holdout evaluation was run for archive verification.

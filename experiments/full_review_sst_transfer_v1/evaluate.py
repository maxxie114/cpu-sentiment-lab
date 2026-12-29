"""Frozen IMDb-to-SST transfer; no training, calibration, or endpoint selection."""
import argparse
import hashlib
import html
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import BertTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/full_review_distillation_v2'))
from cpu_sentiment.data import HASHES, SOURCE, fetch_files, load_split
from model import ARCH, ReviewTransformer, pack


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(text):
    text = re.sub(r'<br\s*/?>', ' ', html.unescape(text), flags=re.I)
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().replace('’', "'").split())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / 'freeze.json').exists():
        raise RuntimeError('Use a fresh output directory; preserve prior evaluations.')
    w = a.archive / 'full-review-distillation-v2'
    cases = a.archive / 'jev-comparison-v1/cases.json'
    assert sha(cases) == json.loads((cases.parent / 'freeze.json').read_text())['cases_sha256']
    roots = [r for r in json.loads(cases.read_text()) if r['dataset'] == 'sst']
    assert len(roots) == 6047
    fetch_files(a.out / 'sst', SOURCE, {k: v for k, v in HASHES.items() if k.endswith('.test')})
    test = [dict(id=r.id, text=r.text, label=r.label) for r in load_split(a.out / 'sst', 'test')]
    datasets = {'sst_training_roots_comparison': roots, 'sst_official_test_reused': test}
    nomination = json.loads((w / 'nomination.json').read_text())
    vocab = w / 'artifacts/distilled/vocab.txt'
    assert sha(vocab) == '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
    for m in nomination['models'].values():
        assert sha(w / m['file']) == m['best']['weights_sha256']
    freeze = dict(created_utc=datetime.now(timezone.utc).isoformat(), arch=ARCH,
                  nomination=nomination, vocab_sha256=sha(vocab), cases_sha256=sha(cases),
                  model_source_sha256=sha(ROOT / 'experiments/full_review_distillation_v2/model.py'),
                  evaluator_sha256=sha(Path(__file__)), device=a.device, precision='float32',
                  threshold='logit > 0; ties negative', chunk_budget=64, truncation=False,
                  datasets={k: dict(n=len(v), ordered_rows_sha256=hashlib.sha256(json.dumps([(r['id'], r['text'], r['label']) for r in v]).encode()).hexdigest()) for k, v in datasets.items()})
    save(a.out / 'freeze.json', freeze)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.30)
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True, model_max_length=1000000)
    keys = json.loads((w / 'dataset/private-text-keys.json').read_text())
    fit_keys, dev_keys = set(keys[:70564]), set(keys[70564:])
    report = dict(freeze_sha256=sha(a.out / 'freeze.json'), results={})
    for name, rows in datasets.items():
        texts = [clean(r['text']) for r in rows]
        ids = [x or [100] for x in tok(texts, add_special_tokens=False, truncation=False)['input_ids']]
        labels = np.array([r['label'] for r in rows])
        hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        fit_overlap = np.array([h in fit_keys for h in hashes])
        dev_overlap = np.array([h in dev_keys for h in hashes])
        result = dict(n=len(rows), exact_fit_overlap=int(fit_overlap.sum()), exact_dev_overlap=int(dev_overlap.sum()), models={})
        for arm, meta in nomination['models'].items():
            model = ReviewTransformer(**ARCH).to(a.device)
            model.load_state_dict(load_file(str(w / meta['file'])), strict=True)
            model.eval()
            logits = []
            start = 0
            with torch.inference_mode():
                while start < len(ids):
                    end, chunks = start, 0
                    while end < len(ids) and end-start < 64:
                        count = max(1, (len(ids[end])+125)//126)
                        if end > start and chunks+count > 64:
                            break
                        chunks += count
                        end += 1
                    logits.extend(model(*pack(ids[start:end], a.device)).cpu().tolist())
                    start = end
            scores = np.array(logits, dtype=np.float32)
            assert np.isfinite(scores).all() and len(scores) == len(labels)
            path = a.out / f'{name}-{arm}.npz'
            np.savez_compressed(path, logits=scores, labels=labels, fit_overlap=fit_overlap, dev_overlap=dev_overlap)
            correct = (scores > 0) == labels
            keep = ~(fit_overlap | dev_overlap)
            result['models'][arm] = dict(correct=int(correct.sum()), accuracy=float(correct.mean()),
                no_exact_fit_or_dev_overlap=dict(n=int(keep.sum()), correct=int(correct[keep].sum()), accuracy=float(correct[keep].mean())),
                predictions_sha256=sha(path))
            print(name, arm, result['models'][arm], flush=True)
            del model
        report['results'][name] = result
    save(a.out / 'results.json', report)


if __name__ == '__main__':
    main()

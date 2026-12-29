"""One official evaluation, gated by the pre-test frozen validation nomination."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from expert_model import ExpertTransformer, pack

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'phrase_set_transformer_v1'
sys.path.append(str(SOURCE))
from tokenizer import encode
from prepare import read, save, sha
sys.path.insert(0, str(HERE.parents[1]/'src'))
from cpu_sentiment.data import load_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    a = p.parse_args(); w = a.run
    assert not (w/'test-start.json').exists(), 'Never overwrite an earlier final evaluation'
    freeze = read(w/'freeze.json'); nominee = read(w/'nomination.json'); row = nominee['selected']
    assert nominee['selected_before_test'] and nominee['freeze_sha256'] == sha(w/'freeze.json')
    assert sha(Path(row['file'])) == row['weights_sha256']
    assert all(row['validation'][d]['correct'] >= freeze['minimum_correct'][d] for d in ('imdb','sst'))
    for name, value in freeze['sources'].items(): assert sha(HERE/name) == value
    for name, value in freeze['helper_sources'].items(): assert sha(SOURCE/name) == value
    assert sha(a.parent/'data/ready.json') == freeze['parent_data_sha256']
    audit = read(w/'pattern-audit.json')
    for split, value in audit['hashes'].items(): assert sha(w/f'patterns-{split}.jsonl') == value
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    assert torch.cuda.is_available(); torch.cuda.set_per_process_memory_fraction(.30)
    model = ExpertTransformer(freeze['arch'], row['experts']).cuda()
    model.load_state_dict(load_file(row['file'])); model.eval()
    vocab = read(a.parent/'data/vocab.json')
    save(w/'test-start.json', dict(nomination_sha256=sha(w/'nomination.json'),
        evaluation_sources={n:sha(HERE/n) for n in ('finalize.py','expert_model.py','base_model.py','predict.py')},
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    path = a.archive/'imdb-final-transfer/test-00000-of-00001.parquet'
    assert sha(path) == 'b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
    imdb = pq.read_table(path).to_pydict()
    sst = load_split(a.archive/'full-review-sst-transfer-v1/sst', 'test')
    datasets = {'imdb': (imdb['text'], np.array(imdb['label'])), 'sst': ([r.text for r in sst], np.array([r.label for r in sst]))}
    results = {}; checks = {}
    for domain, (texts, labels) in datasets.items():
        sequences = [encode(text, vocab) for text in texts]
        logits = []; start = 0
        with torch.inference_mode():
            while start < len(sequences):
                end = start; width = 0
                while end < len(sequences) and end-start < 64:
                    new = max(width, len(sequences[end]))
                    if end > start and new*(end-start+1) > 16384: break
                    end += 1; width = new
                logits.extend(model(pack(sequences[start:end], 'cuda')).float().cpu().tolist()); start = end
        z = np.array(logits); assert len(z) == len(labels) and np.isfinite(z).all()
        file = w/f'test-{domain}.npz'; np.savez_compressed(file, logits=z, labels=labels)
        count = int(((z>0)==labels).sum()); teacher = {'imdb':22993, 'sst':1439}[domain]
        with np.load(file) as saved:
            assert sum(int((float(x)>0)==int(y)) for x,y in zip(saved['logits'], saved['labels'])) == count
        results[domain] = dict(n=len(labels), correct=count, accuracy=count/len(labels), teacher_correct=teacher, beats_teacher=count>teacher)
        checks[domain] = dict(sha256=sha(file), independently_recounted=True)
        print('FINAL', domain, json.dumps(results[domain]), flush=True)
    results['beats_teacher_on_both'] = all(results[d]['beats_teacher'] for d in ('imdb','sst'))
    results['equal_dataset_mean'] = sum(results[d]['accuracy'] for d in ('imdb','sst'))/2
    results['test_reused'] = True; results['nomination_sha256'] = sha(w/'nomination.json')
    save(w/'test-results.json', results); save(w/'test-verification.json', checks)
    bundle = w/'selected-model'; bundle.mkdir()
    for name in ('expert_model.py','base_model.py','predict.py'): shutil.copy2(HERE/name, bundle/name)
    shutil.copy2(SOURCE/'tokenizer.py', bundle/'tokenizer.py')
    shutil.copy2(a.parent/'data/vocab.json', bundle/'vocab.json')
    shutil.copy2(row['file'], bundle/'model.safetensors')
    save(bundle/'model.json', dict(arch=freeze['arch'], experts=row['experts'], weights_sha256=row['weights_sha256'], teacher_needed=False, dataset_id_needed=False, test_results=results))
    save(w/'complete.json', dict(status='final_evaluation_complete', results=results))


if __name__ == '__main__': main()

"""Fixed baseline and a hash-locked, single-unseal test evaluation."""
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import audit, load_split, sha256
from .model import load_bundle, predict_one, tokenize
from .train import predict, quality, scores
from .util import get_json, put_json, rss_mb

RULE = ('Completed, early-stopped, or budget-stopped non-benchmark runs only. '
        'Rank by best dev accuracy descending, then dev macro F1 descending, then run ID ascending. '
        'Within each run, exact metric ties retain the earliest epoch. '
        'Freeze the leading run in each Transformer family; the overall leader is the final chat model. '
        'Report the fixed baseline and both family winners once on test. No test-seed search.')
KINDS = ('scratch', 'pretrained')
BASELINE = {'ngram_range': [1, 2], 'min_df': 2, 'max_features': 40000, 'sublinear_tf': True,
            'strip_accents': 'unicode', 'C': 4., 'max_iter': 1000, 'seed': 17}


def fit_baseline(train):
    c = BASELINE
    classifier = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=tuple(c['ngram_range']), min_df=c['min_df'],
                                  max_features=c['max_features'], sublinear_tf=c['sublinear_tf'],
                                  strip_accents=c['strip_accents'])),
        ('logreg', LogisticRegression(C=c['C'], max_iter=c['max_iter'], random_state=c['seed'], solver='liblinear')),
    ])
    return classifier.fit([r.text for r in train], [r.label for r in train])


def baseline(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    start = time.perf_counter()
    train, dev = (load_split(a.data, split) for split in ('train', 'dev'))
    fit_start = time.perf_counter()
    model = fit_baseline(train)
    fit_seconds = time.perf_counter() - fit_start
    cl = model.named_steps['logreg']
    record = {'id': 'baseline', 'kind': 'tfidf_logistic', 'config': BASELINE, 'status': 'complete',
              'parameters': int(cl.coef_.size + cl.intercept_.size), 'features': int(cl.coef_.size),
              'training_seconds': fit_seconds, 'threads': a.threads, 'device': 'cpu',
              'validation': scores([r.label for r in dev], model.predict([r.text for r in dev])),
              'peak_rss_mib': rss_mb(), 'elapsed_seconds': time.perf_counter()-start}
    put_json(a.out, record)
    print(record)


def rank(entries):
    return sorted(entries, key=lambda r: (-quality(r['best']['validation'])[0],
                                         -quality(r['best']['validation'])[1], r['id']))


def run_logs(runs):
    return [get_json(p) for p in sorted(runs.glob('*/run.json'))]


def pack_hashes(path):
    return {p.name: sha256(p) for p in sorted(path.iterdir()) if p.is_file()}


def freeze(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    eligible = rank([r for r in run_logs(a.runs) if r['status'] in ('complete', 'early_stop', 'time_limit') and r['best']])
    if not eligible:
        raise ValueError('No completed Transformer candidates')
    baseline_path = a.runs / 'baseline.json'
    if get_json(baseline_path)['config'] != BASELINE:
        raise ValueError('Unexpected baseline configuration')
    winners = {}
    for r in eligible:
        kind = r['config']['kind']
        if kind not in winners:
            rel = Path(r['id']) / 'best' / f"epoch-{r['best']['epoch']}"
            winners[kind] = {'id': r['id'], 'epoch': r['best']['epoch'], 'validation': r['best']['validation'],
                             'bundle': rel.as_posix(), 'files': pack_hashes(a.runs / rel),
                             'log_sha256': sha256(a.runs / r['id'] / 'run.json')}
    frozen = {'rule': RULE, 'selected': eligible[0]['id'], 'selected_kind': eligible[0]['config']['kind'],
              'baseline_sha256': sha256(baseline_path), 'winners': winners,
              'eligible_order': [r['id'] for r in eligible]}
    put_json(a.out, frozen)
    print(f"Frozen overall winner: {frozen['selected']}")


# Authored probes, not SST text. Used for latency (not accuracy) and diagnostics.
PROBES = [
    ('direct praise', 'The soundtrack was lovely and the lead made every quiet moment count.'),
    ('direct criticism', 'The plot wandered for two hours and gave me no reason to care.'),
    ('negation', 'I did not expect to like it, but I left smiling.'),
    ('mixed sentiment', 'The cast was wonderful; the story was a complete mess.'),
    ('sarcasm', 'Just what I wanted: ninety minutes of people explaining the plot to each other.'),
    ('neutral input', 'The film starts at seven.'),
    ('domain shift', 'My bank reversed the duplicate charge in five minutes.'),
]


def latency(model, tok, meta):
    timings = []
    for i in range(100):
        text = PROBES[i % len(PROBES)][1]
        start = time.perf_counter_ns()
        predict_one(model, tok, meta, text)
        if i >= 30:
            timings.append((time.perf_counter_ns()-start) / 1e6)
    return {'unit': 'ms', 'batch': 1, 'warmup': 30, 'samples': 70, 'includes_tokenization': True,
            'p50': float(np.percentile(timings, 50)), 'p95': float(np.percentile(timings, 95))}


def claim_test(marker, freeze_file):
    """Refuse a second unseal using the same output directory."""
    with marker.open('x', encoding='utf-8') as fd:
        fd.write(f'Frozen selection SHA-256: {sha256(freeze_file)}\n')


def evaluate(a):
    frozen = get_json(a.freeze)
    if frozen['rule'] != RULE:
        raise ValueError('Unexpected frozen selection rule')
    a.out.mkdir(parents=True, exist_ok=True)
    marker = a.out / 'test-opened.txt'
    if marker.exists():
        raise FileExistsError('Test already opened for this output directory')
    baseline_path = a.runs / 'baseline.json'
    if sha256(baseline_path) != frozen['baseline_sha256'] or get_json(baseline_path)['config'] != BASELINE:
        raise ValueError('Frozen baseline changed')
    loaded = {}
    for kind, entry in frozen['winners'].items():
        path = a.runs / entry['bundle']
        if pack_hashes(path) != entry['files'] or sha256(a.runs / entry['id'] / 'run.json') != entry['log_sha256']:
            raise ValueError(f'Frozen inputs changed: {kind}')
        loaded[kind] = load_bundle(path)
    train, dev = (load_split(a.data, split) for split in ('train', 'dev'))
    base = fit_baseline(train)
    if scores([r.label for r in dev], base.predict([r.text for r in dev])) != get_json(baseline_path)['validation']:
        raise ValueError('Baseline refit failed to reproduce validation')
    # Do not move test parsing or test duplicate auditing above this boundary.
    claim_test(marker, a.freeze)
    test = load_split(a.data, 'test')
    tx, ty = [r.text for r in test], [r.label for r in test]
    result = {'selected_kind': frozen['selected_kind'], 'selected': frozen['selected'], 'models': {},
              'test_split': 'original labeled SST binary full sentences; no GLUE test',
              'device': 'cpu', 'threads': a.threads, 'freeze_sha256': sha256(a.freeze)}
    base_log = get_json(baseline_path)
    result['models']['baseline'] = {'validation': base_log['validation'], 'parameters': base_log['parameters'],
                                    'test': scores(ty, base.predict(tx))}
    for kind, (model, tok, meta) in loaded.items():
        entry = frozen['winners'][kind]
        run = get_json(a.runs / entry['id'] / 'run.json')
        pred = predict(model, kind, tokenize(tx, kind, tok, meta['max_len']), run['config']['batch'])
        result['models'][kind] = {'id': entry['id'], 'validation': entry['validation'],
                                  'test': scores(ty, pred), 'best_epoch': entry['epoch'],
                                  'parameters': run['parameters']}
        if kind == frozen['selected_kind']:
            result['selected_cpu_latency'] = latency(model, tok, meta)
            result['selected_synthetic_probes'] = [dict(probe=p, text=t, **predict_one(model, tok, meta, t)) for p, t in PROBES]
            result['selected_first_error_ids'] = [r.id for r, guess in zip(test, pred) if r.label != guess][:12]
    result['evaluation_peak_rss_mib'] = rss_mb()
    put_json(a.out / 'metrics.json', result)
    put_json(a.out / 'duplicate-audit.json', audit({'train': train, 'dev': dev, 'test': test}))
    print(result)

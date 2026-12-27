"""Post-freeze evidence checks. Default: public aggregates, stdlib only.

With --private-run and --sst-dir: re-derive paired statistics from saved
predictions and the pinned reused dev rows. Does not load any model.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'reports' / 'full-root-penalty'
PAIRS = [('old', 461), ('broad', 461), ('old', 467), ('broad', 467)]
N = 872
PINS = {
    'protocol.json': '2ac572bbdc72289c7754b4cbfeeef921f5f74d5f33179ff1b4ac48d545ad7149',
    'freeze.json': 'cf19e88b8bddef919e9cbb70838b33e93ea5e7a064074f1a906d35d61b7a303b',
    'report.json': '6850f66248e53ead27c069faef0510b8f5cf836fe0cfc9efb1f6a54af65373bc',
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def strict_predictions(x, n=N):
    require(type(x) is list and len(x) == n and
            all(type(v) is int and v in (0, 1) for v in x), 'expected binary integer predictions')
    return x


def audit_counts(histogram, pairs):
    """Each histogram key is the per-sentence change in four correctness flags."""
    require(len(pairs) == 4 and sum(histogram.values()) == N, 'wrong count')
    for code, count in histogram.items():
        require(len(code) == 4 and set(code) <= set('0+-') and type(count) is int and count > 0,
                'invalid outcome pattern')
    for j, p in enumerate(pairs):
        for sign, field in [('+', 'corrected'), ('-', 'newly_wrong')]:
            require(sum(n for k, n in histogram.items() if k[j] == sign) == p[field], field)


def public(folder=EVIDENCE):
    for name, expected in PINS.items():
        require(sha(folder / name) == expected, name)
    protocol, frozen, report = [read(folder / n) for n in PINS]
    marker = read(folder / 'dev-opened.json')
    require(all(v['original_test_opened'] is False for v in (protocol, frozen, report, marker)), 'split')
    require(report['freeze_sha256'] == marker['freeze_sha256'] == PINS['freeze.json'] and
            frozen['protocol_sha256'] == PINS['protocol.json'], 'freeze binding')
    by_name = {f"{r['arm']}-{r['seed']}": r for r in frozen['arms']}
    require(len(frozen['arms']) == len(by_name) == 8 and
            set(by_name) == set(report['results']) == set(protocol['arms']), 'arm inventory')
    for name, r in by_name.items():
        v = report['results'][name]
        require(r['updates'] == len(r['rng_trace']) == len(r['grad_norms']) == 126 and
                set(r['checkpoint_sha256s']) == {'42', '84', '126'} and
                r['checkpoint_sha256'] == r['checkpoint_sha256s']['126'], 'checkpoint records')
        require(v['name'] == name and v['model_sha256'] == r['bundle_sha256']['model.safetensors'] and
                v['dev_rows_sha256'] == marker['dev_rows_sha256'], 'result identity')
        require(v['n'] == N and 0 <= v['correct'] <= N and v['accuracy'] == v['correct'] / N and
                math.isfinite(v['cross_entropy']) and v['cross_entropy'] >= 0, 'arm metrics')
    require([(p['source'], p['seed']) for p in report['paired']] == PAIRS, 'pair order')
    net = 0
    for (s, seed), p in zip(PAIRS, report['paired']):
        t, c = f'{s}-l2sp-{seed}', f'{s}-sham-{seed}'
        for k in ('rng_trace', 'post_update_rng_sha256', 'plan_sha256'):
            require(by_name[t][k] == by_name[c][k], 'paired RNG or input plan')
        diff = report['results'][t]['correct'] - report['results'][c]['correct']
        require(diff == p['corrected'] - p['newly_wrong'] and diff / N == p['l2sp_minus_sham'], 'delta')
        net += diff
    require(net / (N * len(PAIRS)) == report['primary_mean_l2sp_minus_sham'], 'mean')
    audit_counts(read(folder / 'change-patterns.json'), report['paired'])
    return protocol, report


def private(run, sst, protocol, report):
    import numpy as np
    from cpu_sentiment.data import load_split
    from cpu_sentiment.scratch_data import key
    rows = load_split(sst, 'dev')
    sequence = [[r.id, key(r.text), r.label] for r in rows]
    dh = hashlib.sha256(json.dumps(sequence, separators=(',', ':')).encode()).hexdigest()
    gold = [r.label for r in rows]
    require(len(rows) == N, 'row count')
    require({d.name for d in (run / 'dev').iterdir()} == set(report['results']), 'cache inventory')
    hits = {}
    for name, v in report['results'].items():
        path = run / 'dev' / name / 'prediction.json'
        require(sha(path) == path.with_name('sha256.txt').read_text().strip(), 'cache digest')
        rec = read(path)
        raw = strict_predictions(rec.pop('predictions'))
        require(rec == v and v['dev_rows_sha256'] == dh, 'cache metadata')
        hits[name] = [int(x == y) for x, y in zip(raw, gold)]
        require(sum(hits[name]) == v['correct'], 'cache correctness')
    changes = [[a - b for a, b in zip(hits[f'{s}-l2sp-{seed}'], hits[f'{s}-sham-{seed}'])]
               for s, seed in PAIRS]
    patterns = Counter(''.join({1: '+', 0: '0', -1: '-'}[x] for x in row) for row in zip(*changes))
    audit_counts(patterns, report['paired'])
    require(patterns == read(EVIDENCE / 'change-patterns.json'), 'pattern mismatch')
    # All keys are distinct here. One shared group draw per replicate for all four arm pairs.
    keys = [r[1] for r in sequence]
    require(len(set(keys)) == N, 'unexpected duplicate group')
    order = sorted(range(N), key=keys.__getitem__)
    total = np.asarray([sum(col) for col in zip(*changes)], dtype=np.int64)[order]
    rng = np.random.default_rng(protocol['config']['bootstrap_seed'])
    sample = [int(total[rng.integers(N, size=N)].sum()) / (4*N)
              for _ in range(protocol['bootstrap_replicates'])]
    ci = np.quantile(sample, [.025, .975]).tolist()
    require(ci == report['paired_group_bootstrap_95'], 'bootstrap interval')
    print(f'Private: {N} unique groups; {4*2*N} strict predictions; paired interval verified: {ci}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-run', type=Path)
    parser.add_argument('--sst-dir', type=Path)
    args = parser.parse_args()
    if bool(args.private_run) != bool(args.sst_dir):
        parser.error('supply both private paths or neither')
    protocol, report = public()
    print('Public: hashes, arm metadata, pairing, change histogram and arithmetic verified.')
    if args.private_run:
        private(args.private_run, args.sst_dir, protocol, report)


if __name__ == '__main__':
    main()

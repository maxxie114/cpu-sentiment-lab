"""Validate the public aggregate records, not private tensor values or inference."""
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent / 'evidence'
PROTOCOL = '7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920'
ROWS = 'afdac0539efed194fef3b65cd6e9f62e1b1f2227f92f63bbe4f6ee839bc89b7f'
EVALUATOR = '04eb318d0c8535d643280fe0f773fd07ba31dcf6c1ccf3cbf775b56cec7ccb9a'
SEEDS = (503, 509, 521)
METHODS = ('replay', 'edit', 'anneal')
N = 872


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def h(name):
    return digest((HERE / name).read_bytes())


def read(name):
    return json.loads((HERE / name).read_bytes())


def changes(table, pairs):
    histogram = table['anonymous_patterns']
    check(len(pairs) == 3 and sum(histogram.values()) == N, 'pattern total')
    check(table['unique_rows_changing'] == N - histogram.get('000', 0), 'row total')
    for code, count in histogram.items():
        check(len(code) == 3 and set(code) <= set('+-0') and type(count) is int and count > 0, 'pattern')
    for j, pair in enumerate(pairs):
        for sign, field in (('+','corrected'), ('-','newly_wrong')):
            check(sum(k for p, k in histogram.items() if p[j] == sign) == pair[field], field)


def verify():
    spec, freeze, marker, report, receipt, timings, audit = [
        read(k + '.json') for k in ('protocol', 'freeze', 'dev-opened', 'report', 'receipt', 'timing', 'primary-audit')]
    check(h('protocol.json') == PROTOCOL == report['protocol_sha256'] == freeze['protocol'] == marker['protocol_sha256'], 'protocol')
    check(h('freeze.json') == audit['freeze_sha256'] == report['freeze_sha256'] == marker['freeze_sha256'], 'freeze')
    check(h('receipt.json') == audit['receipt_sha256'], 'receipt')
    check(h('report.json') == audit['report_sha256'] == receipt['report'], 'report')
    check(h('dev-opened.json') == receipt['marker'] and h('timing.json') == receipt['timing'], 'inference/timing')
    check(marker['rows'] == report['rows'] == ROWS and report['source'] == EVALUATOR == marker['evaluator_sha256'], 'input identity')
    check(all(x['original_test_opened'] is False for x in (spec, freeze, marker, report)), 'split marker')
    check(report['nominee'] == freeze['nominee'] == spec['nominee'] == 'unchanged seed201', 'nominee')
    arms = {f'{s}-{m}' for s in SEEDS for m in METHODS}
    check(arms == set(spec['arms']) == set(freeze['arms']) == set(report['endpoints']) == set(timings['arms']) == set(receipt['caches']), 'arm inventory')
    check(len(set(spec['initial'].values())) == 3, 'three initial states')
    check(len(spec['checkpoints']) == 25 and spec['steps'] == 5082, 'update budget')
    check(report['groups'] == N and report['draws'] == audit['grouped_draws'] == 20000 and report['rng'] == 20261227, 'bootstrap identity')
    check(audit['patterns_in_seed_order'] == list(SEEDS) and audit['strict_predictions'] == 9*N, 'prediction inventory')
    for seed in SEEDS:
        triples = []
        for method in METHODS:
            name = f'{seed}-{method}'
            row = report['endpoints'][name]
            st = freeze['arms'][name]
            timing = timings['arms'][name]
            check(type(row['correct']) is int and 0 <= row['correct'] <= N and row['n'] == N and row['accuracy'] == row['correct']/N, name)
            check(math.isfinite(row['cross_entropy']) and row['cross_entropy'] >= 0, 'cross-entropy')
            check(st['initial'] == spec['initial'][str(seed)] and st['steps'] == spec['steps'], 'starting point and endpoint')
            binding = {'protocol':PROTOCOL, 'seed':seed, 'arm':method, 'plan':spec['plans'][str(seed)]}
            check(st['binding'] == digest(json.dumps(binding,sort_keys=True,separators=(',',':')).encode()), 'plan binding')
            check(st['charged_s'] == timing['charged_s'] and 0 < st['charged_s'] <= spec['cap_wall_seconds_per_arm'], 'arm wall cap')
            check(timing['checkpoints'] == 25 and 0 <= timing['clipped_expanded'] <= 4830 and 0 <= timing['clipped_roots'] <= 252, 'checkpoint counts')
            triples.append((st['initial'], st['trace'], st['rng']))
        check(len(set(triples)) == 1, 'unpaired RNG or initialization')
    check(report['primary'] == 'edit_minus_replay' and report['secondary'] == 'anneal_minus_edit', 'estimands')
    check(set(report['contrasts']) == set(audit['contrasts']) == {report['primary'], report['secondary']}, 'contrast set')
    for label in (report['primary'], report['secondary']):
        x = report['contrasts'][label]
        changes(audit['contrasts'][label], x['by_seed'])
        treatment, control = label.split('_minus_')
        diffs = []
        for seed,r in zip(SEEDS, x['by_seed']):
            t,c = [report['endpoints'][f'{seed}-{m}']['correct'] for m in (treatment,control)]
            check(r['seed'] == seed and r['corrected'] - r['newly_wrong'] == t - c, 'net difference')
            check(r['difference'] == (t-c)/N, 'paired effect')
            diffs.append(t-c)
        check(x['mean'] == sum(diffs)/(3*N), 'mean effect')
        check(math.isclose(x['seed_sd'], statistics.stdev(diffs)/N, abs_tol=1e-14), 'seed variation')
        lo,hi = x['descriptive_percentile_95']
        check(-1 <= lo <= hi <= 1, 'interval order')
    return report


if __name__ == '__main__':
    result = verify()
    print('Verified aggregate bindings, nine endpoints, 225 checkpoint records by count and paired arithmetic.')
    for label in (result['primary'], result['secondary']):
        print(label, f"{result['contrasts'][label]['mean'] * 100:+.4f} pp")
    print('Checking inference, tensors and exact bootstrap draws requires private evidence.')

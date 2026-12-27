"""Public, stdlib-only aggregate verification. No training, inference or data access."""
from pathlib import Path
import hashlib
import json
import math
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent / 'evidence'
S = (503, 509, 521)
N = 872
CONTRASTS = ('aligned_minus_rotated','aligned_minus_capped','capped_minus_replay')
LOCK = '2802244c6a219f0f71c4fe9f9648028b1db56eb43d5084314eec70041d47822b'
PARENT_REPORT = '504f4ff03b2f62d00c71c86697bb8661284706c36607d15b9f04e42d3116a144'


def require(ok, text):
    if not ok:
        raise ValueError(text)


def same(x, y):
    return math.isclose(x, y, rel_tol=0, abs_tol=1e-13)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exact_percentiles(counts, n):
    """Conditional bootstrap law, not an estimate of deployment uncertainty.

    For one draw, an observed group contributes an integer in [-3,3].
    The sum of n iid draws has the n-fold convolution of that discrete law.
    No group identifiers or row ordering are needed. Probabilities are float64.
    """
    require(n > 0 and type(n) is int and sum(counts.values()) == n and
            all(type(k) is int and -3 <= k <= 3 and type(c) is int and c > 0
                for k, c in counts.items()), 'one-draw law')
    lo = min(counts)
    width = max(counts) - lo
    terms = [(k - lo, v/n) for k,v in sorted(counts.items())]
    p = [1.0]
    for _ in range(n):
        nxt = [0.0] * (len(p)+width)
        for offset, prob in terms:
            for k, a in enumerate(p):
                nxt[k+offset] += a*prob
        p = nxt
    total = math.fsum(p)
    require(abs(total - 1) < 1e-10, 'probability mass')
    def quantile(q):
        mass = 0.
        for j, prob in enumerate(p):
            mass += prob
            if mass >= q * total:
                return (j + n*lo)/(3*n)
        raise ValueError('quantile not found')
    return [quantile(.025), quantile(.975)]


def changes(pattern, pairs):
    require(len(pairs)==3 and sum(pattern.values())==N, 'pair inventory')
    counts = {}
    for code, value in pattern.items():
        require(len(code)==3 and set(code)<=set('+-0') and type(value) is int and value > 0, 'pattern')
        x = code.count('+')-code.count('-')
        counts[x] = counts.get(x,0)+value
    for i, item in enumerate(pairs):
        for sign, field in (('+','corrected'),('-','newly_wrong')):
            require(sum(v for k,v in pattern.items() if k[i]==sign)==item[field], 'paired counts')
    return counts


def verify(root=ROOT):
    rd=lambda file: json.loads((root/file).read_bytes())
    h=lambda file: digest((root/file).read_bytes())
    spec, fr, mark, report, rc, audit = [rd('branch/'+x+'.json') for x in
        ('protocol','freeze','dev-opened','report','receipt','audit')]
    parent, prior, old, ma, pa = [rd('parent/'+x+'.json') for x in
        ('freeze','report','receipt','dev-opened','primary-audit')]
    extra=rd('supplement.json')
    history=rd('checkpoint-records.json'); targets=rd('target-check.json')
    require(h('target-check.json')==spec['dependencies']['contrast.json'] and
            targets['arrays_float32_sha256']==spec['targets'] and targets['nonidentical_after_float32']==6047, 'target hashes')
    require(set(history)==set(spec['arms']), 'history set')
    require(h('branch/protocol.json')==LOCK==fr['protocol']==mark['protocol']==report['protocol'], 'protocol')
    require(h('parent/report.json')==PARENT_REPORT==old['report']==pa['report_sha256'], 'control report')
    require(h('parent/primary-audit.json')==spec['parent_audit'], 'control audit')
    require(h('parent/freeze.json')==fr['parent_freeze']==spec['parent_freeze']==pa['freeze_sha256']==prior['freeze_sha256'], 'control freeze')
    require(h('parent/receipt.json')==spec['parent_receipt']==fr['parent_receipt']==report['parent_receipt']==mark['parent_receipt']==pa['receipt_sha256'], 'control receipt')
    require(h('branch/freeze.json')==mark['freeze']==report['freeze']==audit['freeze'], 'branch freeze')
    require(h('branch/report.json')==rc['report']==audit['report']==extra['report'], 'report')
    require(h('branch/receipt.json')==audit['receipt'] and h('branch/audit.json')==extra['audit'], 'branch receipt or arithmetic audit')
    require(h('branch/dev-opened.json')==rc['marker'] and h('parent/dev-opened.json')==old['marker'], 'scoring receipts')
    require(mark['rows']==ma['rows']==prior['rows'] and mark['tokens']==ma['tokens'] and mark['evaluator']==spec['sources']['confidence_eval.py'], 'scoring identity')
    require(all(x['original_test_opened'] is False for x in [fr,mark,report,spec,ma,prior,parent]), 'split')
    require(report['nominee']==spec['nominee']==fr['nominee']=='unchanged seed201', 'nominee')
    require(report['primary']==spec['primary']==CONTRASTS[0] and tuple(report['secondary'])==tuple(spec['secondary'])==CONTRASTS[1:], 'estimands')
    arms=set(spec['arms']); controls={f'{s}-replay' for s in S}; endpoints=report['endpoints']
    require(len(arms)==9 and arms==set(fr['arms'])==set(rc['caches']) and set(endpoints)==arms|controls, 'arm inventory')
    require(set(extra['quality'])==set(endpoints) and extra['seed_order']==list(S), 'supplement inventory')
    require(set(report['reused_endpoints'])==controls and report['new_inferences']==9 and set(extra['means'])=={'aligned','rotated','capped','replay'}, 'reused endpoints')
    require(audit['verified_predictions']==12*N and audit['new_predictions']==9*N and audit['parent_predictions']==3*N and audit['pairs_verified']==9, 'audit coverage')
    require(spec['draws']==report['draws']==audit['draws']==20000 and report['rng']==spec['bootstrap_seed']==20261228 and report['groups']==N, 'resampling')
    for name, row in endpoints.items():
        seed, variant = name.split('-'); origin=spec['origin'][seed]
        require(row['n']==N and type(row['correct']) is int and 0<=row['correct']<=N and row['accuracy']==row['correct']/N, 'correctness')
        require(math.isfinite(row['cross_entropy']) and row['cross_entropy']>=0, 'loss')
        quality=extra['quality'][name]; err=quality['errors_at_least_95']
        require(.5<=quality['mean_winning_probability']<=1 and .5<=quality['mean_winning_probability_on_errors']<=1
                and 0<=quality['binary_brier']<=1 and type(err) is int and 0<=err<=N-row['correct'], 'quality range')
        if name in controls:
            require(row==prior['endpoints'][name] and origin['replay']==parent['arms'][name]['endpoint'], 'control endpoint')
            continue
        rec=fr['arms'][name];meta={'arm':variant,'plan':origin['plan'],'protocol':LOCK,'seed':int(seed)}
        require(rec['binding']==digest(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()), 'plan')
        require(rec['initial']==origin['initial'] and rec['trace']==origin['trace']['252'] and rec['rng']==origin['final_rng'], 'pairing')
        require(rec['steps']==spec['steps_per_branch']==252 and 0<rec['charged_s']<=spec['arm_cap_seconds'], 'budget')
        chain=history[name]; prev=None
        require([x['step'] for x in chain]==spec['boundaries']==[63,126,189,252], 'boundaries')
        for row in chain:
            require(row['previous']==prev and row['initial']==origin['initial'] and row['binding']==rec['binding'], 'checkpoint link')
            require(row['trace']==origin['trace'][str(row['step'])], 'checkpoint prefix')
            prev=digest((json.dumps(row,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
        require(prev==rec['history'] and chain[-1]['rng']==rec['rng'], 'final checkpoint')
    for method, values in extra['means'].items():
        for field in ('accuracy','cross_entropy'):
            require(same(mean(endpoints[f'{s}-{method}'][field] for s in S),values[field]), 'method means')
        for field in ('mean_winning_probability','mean_winning_probability_on_errors','errors_at_least_95','binary_brier'):
            require(same(mean(extra['quality'][f'{s}-{method}'][field] for s in S),values[field]), 'supplemental means')
    require(set(report['contrasts'])==set(extra['contrasts'])==set(CONTRASTS), 'contrasts')
    for label in CONTRASTS:
        r=report['contrasts'][label]; tr,co=label.split('_minus_'); ds=[]; ls=[]
        patterns=extra['contrasts'][label]['patterns']
        law=changes(patterns,r['by_seed'])
        for s, v in zip(S,r['by_seed']):
            t=endpoints[f'{s}-{tr}']; c=endpoints[f'{s}-{co}']; k=t['correct']-c['correct']
            require(v['seed']==s and v['corrected']-v['newly_wrong']==k and v['difference']==k/N, 'effect')
            ds.append(k/N); ls.append(t['cross_entropy']-c['cross_entropy'])
            require(same(ls[-1],v['ce_change']), 'paired loss')
        require(same(mean(ds),r['mean']) and same(stdev(ds),r['seed_sd']) and same(mean(ls),r['mean_ce_change']), 'seed summaries')
        require(-1<=r['descriptive_percentile_95'][0]<=r['descriptive_percentile_95'][1]<=1, 'interval order')
        require(exact_percentiles(law,N)==extra['contrasts'][label]['conditional_quantiles'], 'discrete group law')
    return report


if __name__=='__main__':
    r=verify()
    print('Verified public locks, 12 summaries, 9 pairs, and conditional quantiles from anonymous counts.')
    for name in CONTRASTS:
        print(name, f"{100*r['contrasts'][name]['mean']:+.4f} pp")
    print('Exact replay of the seeded Monte Carlo draws and model inference require private evidence.')

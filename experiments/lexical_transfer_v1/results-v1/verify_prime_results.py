"""Public, standard-library, artifact-only verification. No dataset or model access."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import prime_exposure as exposure

ROOT=Path(__file__).resolve().parent/'evidence'
SEEDS=(503,509,521)
N=872
LOCK='7325816fd3b85b58c963db764bf154c45079937760ecf97ed8175a731ded6753'
PARENT='39ee9553a4c8c1fe9592e0542aa49afd9e9035e53d0799db3d5b7cb4b49eee08'
RECEIPT='40dcdc328d4c9b16bb904276ca50fdb1411b9f065da16e5ca8903bf9f784e7d2'
REPORT='504f4ff03b2f62d00c71c86697bb8661284706c36607d15b9f04e42d3116a144'
OLD_AUDIT='21ea6435b0300589ab2c4e66ceb0f239491eda7aabe5bc0d8451ab7b29fa478c'
PRIOR_DONE={503:'586a825ab54cb6ec1b7a6c5f66b569fb64f52c946a9dafd92adc3fb6f9a273d6',509:'9aa5589cc5e2579cadf97fde8ed96786eb010cc221da3860f3f2bcf86fe98f8f'}


def need(b,why):
    if not b:raise ValueError(why)


def sha(b):return hashlib.sha256(b).hexdigest()


def canonical(v):return (json.dumps(v,indent=2,allow_nan=False,sort_keys=True)+'\n').encode()


def eq(a,b):return math.isclose(a,b,rel_tol=0,abs_tol=1e-13)


def clock(entries,binding,cap):
    keys=set();n=sum(k.endswith('.open') for k in entries);total=0.;miss=[]
    for j in range(n):
        op=f'{j:04d}.open';cl=f'{j:04d}.closed';keys.add(op);need(op in entries,'ledger gap')
        m=entries[op];need(m==dict(prior=total,binding=binding,max_s=min(270.,cap-total)) and m['max_s']>3.,'ledger carry')
        if cl not in entries:dt=m['max_s'];miss.append(j)
        else:
            keys.add(cl);v=entries[cl];dt=v['elapsed']
            need(v['opening']==sha(canonical(m)) and math.isfinite(dt) and 0<=dt<=m['max_s'],'clock receipt')
        total+=dt
    need(n>=10 and keys==set(entries) and total<=cap,'ledger inventory')
    return total,miss


def arm(seed,lock,done,evidence):
    name=str(seed);o=lock['origin'][name];ref=dict(protocol=LOCK,seed=seed,arm='prime',plan=o['plan'])
    binding=sha(json.dumps(ref,sort_keys=True,separators=(',',':')).encode())
    need(done['binding']==binding and done['steps']==lock['updates']==5082 and done['initial']==o['initial'],'identity')
    if seed in PRIOR_DONE:need(sha(canonical(done))==PRIOR_DONE[seed],'previous completion')
    c=evidence['clock'];rs=evidence['records'];total,miss=clock(c,binding,lock['per_seed_cap_s'])
    need(done['charged_s']==total and not miss and len(c)==(22 if seed==521 else 20),'charged time')
    need([r['step'] for r in rs]==lock['checkpoints'] and len(rs)==8,'boundaries')
    need(evidence['recorded_prefixes']==o['trace'] and set(map(int,o['trace']))==set(lock['checked_prefixes']) and len(o['trace'])==25,'checked trace set')
    need(evidence['protocol']==LOCK and evidence['seed']==seed and evidence['done']==done and evidence['done_sha256']==sha(canonical(done)),'execution binding')
    need(o['initial']==o['shared'] and done['endpoint']!=o['control'],'control identity')
    need(evidence['checks']==dict(compared_raw_trace_entries=5082,identical_rates=5082,optimizer_payload_hashes=8,final_tensor_match=True,final_tensors_differ_from_control=True),'operator checks')
    prev=None
    meta=done['priming'];path=meta['mean_cosine']
    need(meta['steps']==lock['lexical_sgd_steps']==12 and meta['rate']==lock['lexical_rate']==.06 and meta['rows']==30418 and meta['first_id']==104,'lexical recipe')
    need(meta['before']==o['tokens_start'] and meta['target']==o['target'] and meta['after'] not in (meta['before'],meta['target']),'lexical receipt')
    need(len(path)==13 and all(-1<=x<=1 for x in path) and all(v>=u-1e-6 for u,v in zip(path,path[1:])) and path[-1]>path[0],'priming path')
    geom=evidence['lexical_alignment'];need(set(geom)=={'690','4830','5082'},'manipulation inventory')
    for row in geom.values():need(-1<=row['replay']<=1 and -1<=row['prime']<=1 and row['delta']==row['prime']-row['replay'],'manipulation arithmetic')
    measures=evidence['measurements']
    need(eq(measures['segment_wall_s'],sum(r['seconds'] for r in rs)) and eq(measures['segment_cpu_s'],sum(r['process_cpu_s'] for r in rs)) and
         measures['charged_s']==total and measures['peak_mib']==max(r['peak_mib'] for r in rs),'recorded time')
    need(0<=measures['clipped_expanded']<=4830 and 0<=measures['clipped_roots']<=252,'gradient clipping ranges')
    for idx,r in enumerate(rs):
        ci=1+idx+int(seed==521 and idx>=2)
        need(r['seconds']<=c[f'{ci:04d}.closed']['elapsed'],'receipt undercount')
        need(r['binding']==binding and r['initial']==o['initial'] and r['previous']==prev,'record chain')
        need(r['trace']==o['trace'][str(r['step'])],'paired trace')
        need(all(math.isfinite(r[k]) and r[k]>0 for k in ('seconds','peak_mib','process_cpu_s')),'timing')
        prev=sha(canonical(r))
    need(prev==done['history'] and rs[-1]['rng']==done['rng']==o['final_rng'] and rs[-1]['trace']==done['trace'],'terminal record')
    return dict(charged_s=total,segment_wall_s=sum(r['seconds'] for r in rs),segment_cpu_s=sum(r['process_cpu_s'] for r in rs),
                peak_mib=max(r['peak_mib'] for r in rs),unclosed=miss)


def discrete(counts,n):
    """Supplemental inverse-CDF quantiles of n iid empirical draws, via convolution."""
    need(type(n) is int and n>0 and sum(counts.values())==n and
         all(type(k) is int and -3<=k<=3 and type(v) is int and v>0 for k,v in counts.items()),'bootstrap support')
    low=min(counts);span=max(counts)-low;terms=[(x-low,v/n) for x,v in sorted(counts.items())]
    mass=[1.]
    for _ in range(n):
        nxt=[0.]*(len(mass)+span)
        for off,p in terms:
            for i,q in enumerate(mass):nxt[i+off]+=p*q
        mass=nxt
    total=math.fsum(mass);need(abs(total-1.)<1e-10,'bootstrap mass')
    def quantile(t):
        s=0.
        for i,x in enumerate(mass):
            s+=x
            if s>=t*total:return (i+low*n)/(3*n)
        raise ValueError('incomplete law')
    return [quantile(.025),quantile(.975)]


def contrast(r,a):
    hist=a['patterns'];need(sum(hist.values())==N and len(r['by_seed'])==3 and a['seed_order']==list(SEEDS),'group count')
    counts={};ds=[];ls=[]
    for code,v in hist.items():
        need(len(code)==3 and set(code)<=set('0+-') and type(v) is int and v>0,'anonymous patterns')
        k=code.count('+')-code.count('-');counts[k]=counts.get(k,0)+v
    ep=r['endpoints']
    for j,(s,row) in enumerate(zip(SEEDS,r['by_seed'])):
        t,c=ep[f'{s}-prime'],ep[f'{s}-replay']
        fixed,lost=[sum(v for k,v in hist.items() if k[j]==sign) for sign in '+-']
        need(fixed-lost==t['correct']-c['correct'] and fixed<=min(t['correct'],N-c['correct']) and lost<=min(N-t['correct'],c['correct']),'paired total')
        ds.append((fixed-lost)/N);ls.append(t['cross_entropy']-c['cross_entropy'])
        need(row==dict(seed=s,corrected=fixed,newly_wrong=lost,difference=ds[-1],ce_change=ls[-1]),'pair')
    need(eq(statistics.mean(ds),r['mean']) and eq(statistics.stdev(ds),r['seed_sd']) and eq(statistics.mean(ls),r['mean_ce_change']),'contrast')
    lo,hi=r['descriptive_percentile_95'];need(-1<=lo<=hi<=1,'percentile order')
    return counts


def verify(base=ROOT):
    load=lambda f:json.loads((base/f).read_bytes());h=lambda f:sha((base/f).read_bytes())
    lock,fr,r,rc,m,a=[load('prime/'+k+'.json') for k in ('protocol','freeze','report','receipt','dev-opened','audit')]
    old,prior,ctrl,pm,pt,pa=[load('parent/'+k+'.json') for k in ('freeze','report','receipt','dev-opened','timing','primary-audit')]
    need(h('prime/protocol.json')==r['protocol']==fr['protocol']==m['protocol']==LOCK,'study lock')
    need(h('parent/freeze.json')==PARENT==fr['parent_freeze']==lock['parent_freeze']==prior['freeze_sha256']==pa['freeze_sha256'],'parent freeze')
    need(h('parent/receipt.json')==RECEIPT==lock['parent_receipt']==pa['receipt_sha256']==fr['parent_receipt']==r['parent_receipt']==m['controls'],'control receipt')
    need(h('parent/report.json')==REPORT==lock['parent_report']==ctrl['report']==pa['report_sha256'] and
         h('parent/primary-audit.json')==OLD_AUDIT==lock['parent_audit'] and h('parent/timing.json')==ctrl['timing'],'parent measurements')
    need(h('prime/freeze.json')==r['freeze']==m['freeze']==a['freeze'] and h('prime/receipt.json')==a['receipt'],'prime receipt')
    need(h('prime/report.json')==rc['report']==a['report'] and h('prime/dev-opened.json')==rc['marker'] and h('parent/dev-opened.json')==ctrl['marker'],'analysis bindings')
    need(m['rows']==pm['rows']==prior['rows'] and m['tokens']==pm['tokens'] and m['evaluator']==lock['sources']['prime_eval.py'],'input identity')
    need(all(v['original_test_opened'] is False for v in (lock,old,fr,prior,pm,m,r)) and r['nominee']==lock['nominee']==fr['nominee']=='unchanged seed201','scope')
    need(r['primary']==lock['primary']=='prime_minus_replay' and r['groups']==N and r['rng']==lock['rng']==20261231 and
         a['draws']==lock['draws']==r['draws']==20000 and a['predictions_verified']==6*N and a['new_predictions']==a['reused']==3*N,'design')
    new={f'{s}-prime' for s in SEEDS};controls=[f'{s}-replay' for s in SEEDS];evidence=load('execution.json')
    need(new==set(fr['arms'])==set(lock['arms'])==set(rc['caches'])==set(evidence) and r['reused']==controls and set(r['endpoints'])==new|set(controls),'inventory')
    timing={}
    for name,ep in r['endpoints'].items():
        need(ep['n']==N and type(ep['correct']) is int and 0<=ep['correct']<=N and ep['accuracy']==ep['correct']/N and math.isfinite(ep['cross_entropy']) and ep['cross_entropy']>=0,'endpoint')
        s=name.split('-')[0];o=lock['origin'][s]
        if name in controls:
            rec=old['arms'][name];need(ep==prior['endpoints'][name] and rec['endpoint']==o['control'] and rec['initial']==o['shared'] and
                                     rec['rng']==o['final_rng'] and rec['trace']==o['trace']['5082'],'control identity')
            timing[name]=pt['arms'][name]
        else:timing[name]=arm(int(s),lock,fr['arms'][name],evidence[name])
    law=contrast(r,a)
    ex=load('exposure.json');need(ex['audit']==h('prime/audit.json') and ex['report']==a['report'] and ex['manifest']==lock['cache'],'supplement pins')
    stats=exposure.summarize(ex['groups']);need(stats==ex['summary'] and stats['covered']['n']==560 and stats['missing']['n']==312,'exposure counts')
    for method in ('prime','replay'):
        need(sum(g[method+'_correct'] for g in stats.values())==sum(r['endpoints'][str(s)+'-'+method]['correct'] for s in SEEDS),'group reconciliation')
    # One joint table aggregates the same per-sentence net changes across all three seed pairs.
    second={}
    for cells in ex['groups'].values():
        for c in cells.values():
            for i,row in enumerate(c['joint']):
                for j,value in enumerate(row):
                    if value:second[j-i]=second.get(j-i,0)+value
    need(law==second,'disagreement histogram')
    return r,timing,law


if __name__=='__main__':
    result,cost,law=verify();print('Verified 24 linked records, 75 trace prefixes, all six endpoint summaries, paired counts and exposure reconciliation.')
    print('Priming minus replay:',round(100*result['mean'],4),'pp. Locked percentile interval in pp:',[round(100*q,4) for q in result['descriptive_percentile_95']])
    print('Supplemental discrete quantiles in pp:',[round(100*q,4) for q in discrete(law,N)])
    for k in sorted(cost):print(k,'charged s',round(cost[k]['charged_s'],3),'segment wall s',round(cost[k]['segment_wall_s'],3))
    print('Private logs, model bytes and exact seeded row ordering are not reproduced by the public checker.')

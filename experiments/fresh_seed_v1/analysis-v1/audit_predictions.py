"""No neural inference. Recompute the two committed contrasts from private logits.

Intentionally does not import the training/evaluation metrics implementation.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import statistics

import numpy as np
from cpu_sentiment.data import load_split, sha256
from cpu_sentiment.scratch_data import key

EXPECTED_ROWS='afdac0539efed194fef3b65cd6e9f62e1b1f2227f92f63bbe4f6ee839bc89b7f'
SEEDS=(503,509,521)
METHODS=('replay','edit','anneal')


def require(ok,why):
    if not ok:raise ValueError(why)


def read(p):return json.loads(p.read_bytes())


def resample(delta,order,draws=20000):
    """Equivalent only with all 872 groups distinct. Independent blockwise implementation."""
    x=np.asarray(delta,dtype=np.int64)[:,order]
    rng=np.random.default_rng(20261227);counts=[]
    for start in range(0,draws,200):
        selection=rng.integers(len(order),size=(min(draws-start,200),len(order)))
        counts.append(x[:,selection].sum(axis=2))
    samples=np.concatenate(counts,axis=1)/(len(order)*3)
    return np.percentile(samples,[2.5,97.5],axis=1).T


def statistics_from_hits(hits,order,record):
    deltas=[];tables={}
    for t,c in [('edit','replay'),('anneal','edit')]:
        label=t+'_minus_'+c;r=record[label];all_changes=[];differences=[]
        require(len(r['by_seed'])==3,'missing seed')
        for seed,pair in zip(SEEDS,r['by_seed']):
            z=[a-b for a,b in zip(hits[f'{seed}-{t}'],hits[f'{seed}-{c}'])]
            up,down=z.count(1),z.count(-1);diff=(up-down)/len(z)
            require(pair==dict(seed=seed,corrected=up,newly_wrong=down,difference=diff),'per-seed counts')
            all_changes.append(z);differences.append(diff)
        net=[sum(v) for v in zip(*all_changes)]
        require(r['mean']==sum(net)/(3*len(net)) and math.isclose(r['seed_sd'],statistics.stdev(differences),abs_tol=1e-14),'mean or seed spread')
        deltas.append(net)
        counts=Counter(''.join({1:'+',0:'0',-1:'-'}[i] for i in row) for row in zip(*all_changes))
        tables[label]=dict(anonymous_patterns=dict(counts),unique_rows_changing=len(net)-counts['000'])
    ci=resample(deltas,order)
    for result,label in zip(ci,tables):
        require(np.allclose(result,record[label]['descriptive_percentile_95'],atol=1e-14,rtol=0),'paired bootstrap')
    return tables


def audit(folder,sst,freeze,fh,rh):
    require(sha256(folder/'receipt.json')==rh and sha256(freeze)==fh,'unbound analysis')
    receipt=read(folder/'receipt.json');fr=read(freeze)
    for k,n in [('report','report.json'),('timing','timing.json'),('marker','dev-opened.json')]:
        require(sha256(folder/n)==receipt[k],'receipt drift')
    report=read(folder/'report.json');marker=read(folder/'dev-opened.json')
    names={f'{s}-{a}' for a in METHODS for s in SEEDS}
    require(set(fr['arms'])==set(receipt['caches'])==set(report['endpoints'])==names,'inventory')
    require(report['freeze_sha256']==marker['freeze_sha256']==fh and report['protocol_sha256']==fr['protocol'],'identity')
    require(all(r['original_test_opened'] is False for r in (report,marker,fr)),'split flag')
    require(report['rng']==20261227 and report['draws']==20000 and report['groups']==872,'resampling')
    require({x.name for x in sst.iterdir()}=={f'stsa.{kind}.{split}' for kind in ['fine','binary'] for split in ['train','dev']}
            and not any(x.is_symlink() for x in sst.iterdir()),'SST inventory')
    rows=load_split(sst,'dev');keys=[key(r.text) for r in rows];gold=[r.label for r in rows]
    d=hashlib.sha256(json.dumps([[r.id,k,r.label] for r,k in zip(rows,keys)],separators=(',',':')).encode()).hexdigest()
    require(d==EXPECTED_ROWS==marker['rows']==report['rows'] and len(set(keys))==len(rows)==872,'ordered rows')
    hits={};errs=[]
    for name in sorted(names):
        path=folder/(name+'.json');require(sha256(path)==receipt['caches'][name],'cache digest')
        v=read(path);p=v['predictions'];logits=v['logits']
        require(v['endpoint']==fr['arms'][name]['endpoint'] and v['name']==name and v['rows']==d and v['marker']==receipt['marker'],'cache ID')
        require(len(p)==len(logits)==872 and all(type(x) is int and x in (0,1) for x in p),'prediction shape or type')
        require(all(len(z)==2 and all(type(u) is float and math.isfinite(u) for u in z) for z in logits),'logits')
        require([int(b>a) for a,b in logits]==p,'argmax')
        hits[name]=[int(x==y) for x,y in zip(p,gold)];correct=sum(hits[name]);r=report['endpoints'][name]
        require(v['correct']==r['correct']==correct and r['n']==v['n']==872 and r['accuracy']==correct/872,'accuracy')
        diff=[z[1-y]-z[y] for z,y in zip(logits,gold)]
        ce=math.fsum(max(0.,x)+math.log1p(math.exp(-abs(x))) for x in diff)/872
        require(r['cross_entropy']==v['cross_entropy'] and math.isclose(r['cross_entropy'],ce,rel_tol=1e-6,abs_tol=1e-7),'cross entropy')
        errs.append(abs(ce-r['cross_entropy']))
    order=sorted(range(872),key=keys.__getitem__)
    result=statistics_from_hits(hits,order,report['contrasts'])
    return dict(report_sha256=receipt['report'],freeze_sha256=fh,receipt_sha256=rh,strict_predictions=9*872,
                max_abs_ce_difference=max(errs),grouped_draws=20000,patterns_in_seed_order=list(SEEDS),
                contrasts=result,scope='Recalculation using saved private logits, not new inference or independent validation.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('folder','sst','freeze','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--freeze-sha',required=True);p.add_argument('--receipt-sha',required=True);a=p.parse_args()
    record=audit(a.folder,a.sst,a.freeze,a.freeze_sha,a.receipt_sha)
    with a.out.open('x') as f:json.dump(record,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(record,indent=2))

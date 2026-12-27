"""Post-audit descriptive diagnostic; no model pass, threshold fit or endpoint selection.

Use only with the authorized original train/dev-only inventory and two sets of
already audited prediction caches. Only anonymous counts and digests leave here.
"""
from pathlib import Path
import argparse
import json
import hashlib

SEEDS=(503,509,521)
LOCK='0797810f9223f9051acb62d4b7987ea12702ce7931b751e3ccf11b1cae4497be'
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
CONTROL='40dcdc328d4c9b16bb904276ca50fdb1411b9f065da16e5ca8903bf9f784e7d2'
CATEGORIES=('covered','missing')
LENGTHS=('up_to_16','17_to_32','33_to_64')


def check(ok,why):
    if not ok:raise ValueError(why)


def sha(path):
    check(path.is_file() and not path.is_symlink(),'not an ordinary file')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):return json.loads(p.read_bytes())


def group(s,counts):
    check(2<len(s)<=64 and s[0]==101 and s[-1]==102 and all(type(x) is int and 0<x<len(counts) for x in s),'input IDs')
    return ('missing' if any(counts[i]==0 for i in s[1:-1]) else 'covered',
            LENGTHS[0] if len(s)<=16 else LENGTHS[1] if len(s)<=32 else LENGTHS[2])


def tabulate(seq,counts,gold,records):
    n=len(seq);check(n==len(gold)>0 and all(type(x) is int and x in (0,1) for x in gold),'labels')
    check(set(records)=={f'{s}-{v}' for s in SEEDS for v in ('context','replay')},'records')
    for p in records.values():
        check(len(p)==n and all(type(i) is int and i in (0,1) for i in p),'integer predictions')
    cells={k:{b:{'n':0,'joint':[[0]*4 for _ in range(4)]} for b in LENGTHS} for k in CATEGORIES}
    for j,s in enumerate(seq):
        k,b=group(s,counts);cell=cells[k][b];cell['n']+=1
        a,t=(sum(records[f'{seed}-{m}'][j]==gold[j] for seed in SEEDS) for m in ('replay','context'))
        cell['joint'][a][t]+=1
    return cells


def summarize(cells):
    check(set(cells)==set(CATEGORIES),'coverage levels');result={}
    for kind,bins in cells.items():
        check(set(bins)==set(LENGTHS),'length levels');n=a=t=shared=0;by={}
        for b,cell in bins.items():
            tab=cell['joint'];check(len(tab)==4 and all(len(row)==4 and all(type(x) is int and x>=0 for x in row) for row in tab),'matrix')
            count=sum(sum(x) for x in tab);check(count==cell['n'] and count>0,'empty or incorrect cell')
            x=sum(i*sum(row) for i,row in enumerate(tab));y=sum(j*k for row in tab for j,k in enumerate(row))
            by[b]=dict(n=count,replay=x/(3*count),context=y/(3*count));n+=count;a+=x;t+=y;shared+=tab[0][0]
        result[kind]=dict(n=n,replay_correct=a,context_correct=t,replay=a/(3*n),context=t/(3*n),
                          all_six_wrong=shared,by_length=by)
    mix={b:sum(v['by_length'][b]['n'] for v in result.values())/sum(v['n'] for v in result.values()) for b in LENGTHS}
    for v in result.values():
        v['standardized']={m:sum(mix[b]*v['by_length'][b][m] for b in LENGTHS) for m in ('replay','context')}
    return result


def generate(a):
    import numpy as np
    import evaluate_frozen as ev
    from frozen_cache import digest
    check(sha(a.branch/'audit.json')==a.audit_sha,'context audit pin')
    audit=read(a.branch/'audit.json');report=read(a.branch/'report.json');rc=read(a.branch/'receipt.json')
    check(sha(a.parent/'receipt.json')==CONTROL==report['parent_receipt'] and report['protocol']==LOCK,'controls or study')
    check(sha(a.branch/'report.json')==audit['report']==rc['report'] and sha(a.branch/'receipt.json')==audit['receipt'] and
          audit['predictions_verified']==5232 and not report['original_test_opened'],'completed scoring required')
    old=read(a.parent/'receipt.json');seq,keys,gold=ev.inputs(a.sst,a.tokenizer)
    for folder,receipt in [(a.parent,old),(a.branch,rc)]:
        p=folder/'dev-opened.json';check(sha(p)==receipt['marker'] and read(p)['tokens']==digest(seq) and read(p)['rows']==ev.ROWS,'ordered input drift')
    check(sha(a.cache/'manifest.json')==MANIFEST,'roster');base=a.cache/'base'
    check(sha(base/'record.json')==read(a.cache/'manifest.json')['base'],'base')
    check(sha(base/'tokens.npy')==read(base/'record.json')['arrays']['tokens'],'roster tokens')
    x=np.load(base/'tokens.npy',mmap_mode='r',allow_pickle=False);check(x.shape==(74749,64) and x.min()>=0 and x.max()<30522,'roster layout')
    counts=np.bincount(x[:66215].ravel(),minlength=30522);counts[[0,101,102]]=0
    absent=[i for s in seq for i in s[1:-1] if counts[i]==0]
    check(len(set(absent))==440 and len(absent)==471 and int((counts>0).sum())==11545,'unmatched coverage definition')
    records={}
    for name,row in report['endpoints'].items():
        parent=name.endswith('-replay');path=(a.parent if parent else a.branch)/(name+'.json');rec=old if parent else rc
        check(sha(path)==rec['caches'][name],'prediction bytes');v=read(path)
        check(v['rows']==ev.ROWS and v['marker']==rec['marker'] and v['name']==name,'cache identity')
        check(v['correct']==sum(y==p for y,p in zip(gold,v['predictions']))==row['correct'],'endpoint count')
        records[name]=v['predictions']
    cells=tabulate(seq,counts,gold,records);stats=summarize(cells)
    check(stats['missing']['n']==312 and stats['covered']['n']==560,'coverage group size')
    check(min(c['n'] for k in cells.values() for c in k.values())>=10,'small cell')
    return dict(audit=a.audit_sha,report=audit['report'],manifest=MANIFEST,n=872,roster_rows=66215,absent_types=440,
                absent_occurrences=471,groups=cells,summary=stats,
                axes='Rows: number of correct replay seeds 0..3. Columns: number of correct type-context seeds 0..3.',
                scope='Additional descriptive check on reused dev. Missing in training contexts does not mean out of vocabulary or prove causality.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('branch','parent','cache','sst','tokenizer','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--audit-sha',required=True);a=p.parse_args();v=generate(a)
    with a.out.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

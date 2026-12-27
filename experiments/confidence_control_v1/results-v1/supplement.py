"""Post-audit descriptive counts, not a new dev evaluation or a training input.

Run only with immutable private predictions; never output rows or texts. The script reads
verified dev labels to identify the direction of each correction. It does not
access any test data. For usage see README.md.
"""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
from statistics import mean
import verify_confidence as v


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(parent, branch, sst, audit_pin):
    from cpu_sentiment.data import load_split
    from cpu_sentiment.scratch_data import key
    v.require(sha(branch/'audit.json')==audit_pin,'requires audited branch')
    audit=read(branch/'audit.json');report=read(branch/'report.json')
    v.require(sha(branch/'receipt.json')==audit['receipt'] and sha(branch/'report.json')==audit['report'] and
              sha(parent/'receipt.json')==report['parent_receipt'] and sha(parent/'report.json')==v.PARENT_REPORT and
              report['protocol']==v.LOCK and audit['verified_predictions']==10464,'analysis pins')
    v.require({x.name for x in sst.iterdir()}=={'stsa.'+t+'.'+s for t in ('fine','binary') for s in ('train','dev')}
              and not any(x.is_symlink() for x in sst.iterdir()),'train/dev only')
    rows=load_split(sst,'dev');gold=[r.label for r in rows]
    payload=json.dumps([[r.id,key(r.text),r.label] for r in rows],separators=(',',':')).encode()
    expected=read(parent/'report.json')['rows']
    v.require(hashlib.sha256(payload).hexdigest()==expected and len({key(r.text) for r in rows})==len(rows)==v.N, 'ordered rows')
    hits={};quality={}
    for name, ep in report['endpoints'].items():
        src=parent if name.endswith('-replay') else branch
        rc=read(src/'receipt.json');path=src/(name+'.json')
        v.require(sha(path)==rc['caches'][name],'cache pin')
        r=read(path); p=r['predictions'];z=r['logits']
        v.require(r['name']==name and r['rows']==expected and r['marker']==rc['marker'] and
                  len(z)==len(p)==v.N and [int(b>a) for a,b in z]==p,'pointer or predictions')
        hits[name]=[int(a==b) for a,b in zip(p,gold)]
        v.require(sum(hits[name])==ep['correct']==r['correct'],'correctness')
        conf=[1/(1+math.exp(-abs(b-a))) for a,b in z]
        wrong=[q for q,h in zip(conf,hits[name]) if not h]
        v.require(wrong,'no mistakes')
        quality[name]=dict(mean_winning_probability=mean(conf),
            mean_winning_probability_on_errors=mean(wrong),errors_at_least_95=sum(q>=.95 for q in wrong),
            binary_brier=mean((q-h)**2 for q,h in zip(conf,hits[name])))
    comparisons={}
    for label in v.CONTRASTS:
        t,c=label.split('_minus_');deltas=[]
        for s in v.S:
            deltas.append([x-y for x,y in zip(hits[f'{s}-{t}'],hits[f'{s}-{c}'])])
        pattern=dict(Counter(''.join({-1:'-',0:'0',1:'+'}[z] for z in row) for row in zip(*deltas)))
        counts=v.changes(pattern,report['contrasts'][label]['by_seed'])
        comparisons[label]=dict(patterns=pattern,conditional_quantiles=v.exact_percentiles(counts,v.N))
    means={}
    for arm in ('replay','capped','aligned','rotated'):
        means[arm]={k:mean(report['endpoints'][f'{s}-{arm}'][k] for s in v.S) for k in ('accuracy','cross_entropy')}
        for k in quality['503-replay']:
            means[arm][k]=mean(quality[f'{s}-{arm}'][k] for s in v.S)
    return dict(report=audit['report'],audit=audit_pin,contrasts=comparisons,quality=quality,means=means,
                seed_order=list(v.S),scope='Supplemental descriptive only. Quantiles by convolution; official estimates unchanged.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for f in ('parent','branch','sst','out'):p.add_argument('--'+f,type=Path,required=True)
    p.add_argument('--audit-sha',required=True);a=p.parse_args()
    result=collect(a.parent,a.branch,a.sst,a.audit_sha)
    with a.out.open('x') as handle:json.dump(result,handle,allow_nan=False,sort_keys=True,indent=2);handle.write('\n')

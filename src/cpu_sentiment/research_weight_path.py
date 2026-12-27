"""Same-lineage weight path, nominated before development scoring, without training or a test."""
import argparse
from pathlib import Path
import time

import torch

from .data import sha256
from .model import load_bundle
from .repr_data import inputs
from .repr_train import save
from .research_local_order import CON, NEG, encode, predict, stats
from .scratch_plus import hashes
from .util import cpu,get_json,put_json,rss_mb


def blend(a,b,c):
    if not 0<=c<=1 or set(a)!=set(b):raise ValueError('Incompatible interpolation')
    result={}
    for k,x in a.items():
        y=b[k]
        if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('Incompatible tensors '+k)
        if not torch.is_floating_point(x):
            if not torch.equal(x,y):raise ValueError('Discrete tensor differs')
            result[k]=x
        elif c==0:result[k]=x
        elif c==1:result[k]=y
        else:result[k]=torch.lerp(x,y,c)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','prior-run','confidence-run','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-weight-path-v1.json'))
    p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    a=p.parse_args();cpu(1);start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True)
    report=a.out/'report.json'
    if report.exists() or (a.out/'dev-opened.json').exists():raise ValueError('Weight path already scored or attempted')
    if any('test' in p.name.lower() for p in a.data.rglob('*') if p.is_file()):raise ValueError('No test file permitted')
    c=get_json(a.config); pri=get_json(a.prior_config);pr=a.prior_run/'refinement-freeze.json';p1=a.confidence_run/'report.json'
    if sha256(pr)!=c['incumbent_freeze_sha256']:raise ValueError('Wrong starting incumbent freeze')
    old=get_json(pr);old_conf=get_json(p1); rec=old['deployment']['record']
    if rec['continued_from']!=old['primary']['feature']['record']['bundle'] or old_conf['lock']['base']!=sha256(pr):
        raise ValueError('Lineage differs')
    source_a=a.prior_run/rec['bundle']; source_b=a.confidence_run/'stratified-high-margin'/'bundle'
    conf=next(x for x in old_conf['runs'] if x['arm']=='stratified-high-margin')
    if hashes(source_a)!=old['deployment']['bundle_sha256'] or hashes(source_b)!=conf['bundle_sha256']:
        raise ValueError('Resolved anchor weights changed')
    m,t,meta=load_bundle(source_a); n,_,metab=load_bundle(source_b)
    if meta['arch']!=metab['arch'] or meta['kind']!=metab['kind'] or hashes(source_a)['vocab.txt']!=hashes(source_b)['vocab.txt']:
        raise ValueError('Model dimensions or tokenizer differ')
    s1={k:v.clone() for k,v in m.state_dict().items()}; s2=n.state_dict(); del n
    _,_,internal,dev,_,_=inputs(a.data,pri);i=encode(t,internal,meta['max_len']);d=encode(t,dev,meta['max_len'])
    records=[]
    for x in c['coefficients_on_confidence']:
        m.load_state_dict(blend(s1,s2,x));records.append(dict(alpha=x,internal=stats(predict(m,i,64),i)))
    best=min(records,key=lambda r:(-r['internal']['accuracy'],r['internal']['ce'],r['alpha'])); alpha=best['alpha'];m.load_state_dict(blend(s1,s2,alpha))
    save(a.out/'bundle',m,source_a,dict(meta,research=dict(stage='train-internal weight interpolation; original SST dev only',alpha_on_confidence=alpha)))
    frozen=dict(nomination=best,all_internal=records,bundle_sha256=hashes(a.out/'bundle'),sources=dict(incumbent=hashes(source_a),confidence=hashes(source_b)),
        source_sha256=sha256(Path(__file__)),config_sha256=sha256(a.config),prior_config_sha256=sha256(a.prior_config),prior_freeze_sha256=sha256(pr),
        confidence_report_sha256=sha256(p1),original_test_opened=False)
    f=a.out/'freeze.json';put_json(f,frozen);put_json(a.out/'dev-opened.json',dict(freeze_sha256=sha256(f),original_test_opened=False))
    subsets={'overall':list(range(len(dev))), 'negation':[j for j,r in enumerate(dev) if NEG.search(r.text)],
             'contrast':[j for j,r in enumerate(dev) if CON.search(r.text)]}
    result=[]
    for x in sorted(set([0.,1.,alpha])):
        m.load_state_dict(blend(s1,s2,x));z=predict(m,d,64);result.append(dict(alpha=x,slices={n:stats(z,d,idx) for n,idx in subsets.items()}))
    put_json(report,dict(nomination=best,freeze_sha256=sha256(f),dev=result,seconds=time.monotonic()-start,max_rss_mib=rss_mb(),original_test_opened=False))
    print('internal nomination',best,'dev scores',result)


if __name__=='__main__':main()

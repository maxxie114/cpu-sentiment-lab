"""Freeze original SST Transformer lineage and measure separate UCI Yelp sentence transfer."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch

from .data import Row,sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .research_evaluate import grouped_delta
from .research_imdb import key,metrics
from .research_ordinal import read_fine_train
from .scratch_plus import batches,hashes,tensor_batch
from .util import cpu,get_json,put_json


def now():return datetime.now(timezone.utc).isoformat()


def freeze(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/n).exists() for n in ('freeze.json','opened.json','local-uci.zip')):raise ValueError('Yelp already frozen or opened')
    c=get_json(a.config); br=a.prior_run/'refinement-freeze.json'; cfg=get_json(a.ordinal_config)
    if sha256(br)!=cfg['base_freeze_sha256']:raise ValueError('Expected pinned prior baseline')
    z=get_json(br)['deployment']; base=a.prior_run/z['record']['bundle']
    if hashes(base)!=z['bundle_sha256']:raise ValueError('Prior bundle changed')
    families=('sst-ordinal','sst-surface'); reports={k:a.run/k/'report.json' for k in families}
    all_=[dict(r,family=k) for k in families for r in get_json(reports[k])['runs']]
    sel=min(all_,key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['arm']))
    target=a.run/sel['family']/sel['arm']/'bundle'
    if hashes(target)!=sel['bundle_sha256']:raise ValueError('Dev experiment bundle changed')
    f=dict(frozen_at_utc=now(),baseline_bundle=str(base.relative_to(a.prior_run)),baseline_sha256=z['bundle_sha256'],
           baseline_dev=get_json(reports['sst-ordinal'])['baseline'],selected=sel,selected_bundle=str(target.relative_to(a.run)),
           reports={k:sha256(p) for k,p in reports.items()},source_sha256=sha256(Path(__file__)),config_sha256=sha256(a.config),
           source_ordinal_config_sha256=sha256(a.ordinal_config),protocol=c,original_sst_test_accessed=False)
    put_json(a.out/'freeze.json',f); print('Yelp freeze',sha256(a.out/'freeze.json'),sel['arm'],sel['dev']['accuracy'],flush=True)


def read_member(dest,cfg):
    with ZipFile(dest) as z:
        # Read only the intended member; do not extract paths or open IMDb/Amazon texts.
        m=z.getinfo(cfg['archive_member'])
        if m.file_size>500_000:raise ValueError('Unexpected UCI member size')
        raw=z.read(m)
    try:s=raw.decode('utf-8-sig')
    except UnicodeDecodeError:s=raw.decode('latin1')
    rows=[]
    for i,line in enumerate(s.splitlines(),1):
        x,y=line.rsplit('\t',1)
        if not x.strip() or y.strip() not in {'0','1'}:raise ValueError('Malformed UCI Yelp example')
        rows.append(Row(f'yelp:{i}',x.strip(),int(y.strip())))
    if len(rows)!=cfg['n'] or np.bincount([r.label for r in rows],minlength=2).tolist()!=cfg['class_counts']:raise ValueError('Unexpected UCI Yelp membership')
    return rows,hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def predict(bundle,rows):
    m,tok,meta=load_bundle(bundle); seq=teacher_tokens(tok,rows,meta['max_len']); d=list(zip(seq,[r.label for r in rows])); out=[]
    for ix in batches(d,96):
        x,mask,_=tensor_batch(d,ix); b=m(x,mask).numpy();out.extend(b[:,1]-b[:,0])
    return np.asarray(out)


def evaluate(a):
    fp=a.out/'freeze.json'; f=get_json(fp); c=get_json(a.config)
    if (f['config_sha256']!=sha256(a.config) or f['source_sha256']!=sha256(Path(__file__)) or f['source_ordinal_config_sha256']!=sha256(a.ordinal_config)
        or any(h!=sha256(a.run/k/'report.json') for k,h in f['reports'].items())):raise ValueError('Yelp frozen protocol changed')
    base=a.prior_run/f['baseline_bundle']; cand=a.run/f['selected_bundle']
    if hashes(base)!=f['baseline_sha256'] or hashes(cand)!=f['selected']['bundle_sha256']:raise ValueError('Yelp frozen checkpoint changed')
    marker=a.out/'opened.json'; dest=a.out/'local-uci.zip'
    if (a.out/'report.json').exists():raise ValueError('Yelp official comparison already finished')
    if not marker.exists():
        if dest.exists():raise ValueError('Existing ZIP without freeze marker')
        with marker.open('x') as p:json.dump(dict(freeze_sha256=sha256(fp),opened_at_utc=now()),p)
    elif get_json(marker)['freeze_sha256']!=sha256(fp):raise ValueError('Yelp marker for different freeze')
    if not dest.exists():
        with urlopen(c['archive'],timeout=45) as r:data=r.read(300_000)
        if not 0<len(data)<300_000:raise ValueError('Unexpected UCI ZIP size')
        p=dest.with_suffix('.part');p.write_bytes(data);p.replace(dest)
    rows,member_sha=read_member(dest,c); yy=np.asarray([r.label for r in rows]); p=predict(cand,rows); q=predict(base,rows)
    fine_train=read_fine_train(a.sst_data/'sst'/'stsa.fine.train'); keys={key(t) for _,t,_ in fine_train}
    kk=[key(r.text) for r in rows];_,g=np.unique(kk,return_inverse=True)
    report=dict(freeze_sha256=sha256(fp),archive_sha256=sha256(dest),member_sha256=member_sha,baseline=metrics(yy,q),candidate=metrics(yy,p),
                paired_candidate_minus_baseline=grouped_delta(yy,p,q,g,c['bootstrap_seed'],c['bootstrap_replicates']),
                exact_original_sst_train_overlap_rows=sum(k in keys for k in kk),distinct_exact_yelp_groups=int(g.max())+1,original_sst_test_accessed=False)
    put_json(a.out/'report.json',report);print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','test'))
    for n in ('run','out','prior-run','sst-data'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--ordinal-config',type=Path,default=Path('configs/research-sst-ordinal-v1.json'));p.add_argument('--config',type=Path,default=Path('configs/research-yelp-eval-v1.json'))
    a=p.parse_args();cpu(1);(freeze if a.action=='freeze' else evaluate)(a)


if __name__=='__main__':main()

"""Freeze separate IMDb model nominations, then one official review-test evaluation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .data import fetch_files,sha256
from .research_hybrid import score_bundle
from .research_imdb import REVISION,TEST_SHA256,key,metrics,read_train,score_model,split_groups
from .util import cpu,get_json,put_json

TEST='test-00000-of-00001.parquet'
BASE=f'https://huggingface.co/datasets/stanfordnlp/imdb/resolve/{REVISION}/plain_text/'
MODULES=('research_imdb.py','research_hybrid.py','research_pseudo.py','research_neural_oof.py','research_ordinal.py','research_surface.py','research_evaluate.py')


def utc():return datetime.now(timezone.utc).isoformat()


def hashes(folder):return {p.name:sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}


def rank(r):return (-r['dev']['accuracy'],r['dev']['loss'],r['name'])


def freeze(a):
    a.out.mkdir(parents=True,exist_ok=True); dest=a.out/'freeze.json'
    if dest.exists() or (a.out/'official-test-opened.json').exists() or (a.test_dir/TEST).exists():raise ValueError('Freeze or official test already exists')
    lr=a.run/'lexical'/'lexical-report.json'; pr=a.run/'pseudo'/'report.json'; nr=a.run/'neural'/'neural-report.json'; sr=a.run/'sst-ordinal'/'report.json'
    oof=a.run/'oof'/'report.json'; sf=a.run/'sst-surface'/'report.json'
    if not all(p.is_file() for p in (lr,pr,nr,sr,oof,sf)):raise ValueError('All planned comparator families must complete before official test freeze')
    l,p,n=(get_json(q) for q in (lr,pr,nr))
    lexical=[dict(r,origin='lexical') for r in l['runs']]+[dict(r,origin='pseudo') for r in p.get('runs',[])]
    cl=min(lexical,key=rank)
    neural=[dict(r['best'],name=f"{r['spec']['mode']}-s{r['spec']['seed']}",spec=r['spec'],origin='neural',model_sha256=r['model_sha256']) for r in n['runs']]
    neural += [dict(r['best'],name=r['name'],spec=r['spec'],origin='oof',model_sha256=r['model_sha256']) for r in get_json(oof)['runs']]
    nn=min(neural,key=rank)
    blend=min((q for q in l['blends'] if q['char_fraction']>0),key=rank)
    roots={}
    def allocate(name,title,src,files,meta=None):
        d=a.out/'bundles'/name; d.mkdir(parents=True,exist_ok=False)
        for fn in files:shutil.copy2(src/fn,d/fn)
        if meta is not None:put_json(d/'model.json',meta)
        roots[name]=dict(candidate=title,sha256=hashes(d))
    allocate('classical',cl,a.run/cl['origin']/cl['name'],('model.json','vocab.json','weights.npz'))
    neural_model=a.run/nn['origin']/nn['name']
    if sha256(neural_model/'model.safetensors')!=nn['model_sha256']:raise ValueError('Chosen neural checkpoint changed')
    allocate('neural',nn,neural_model,('model.safetensors',),nn['spec'])
    d=a.out/'bundles'/'neural'; dataset=a.run/'neural'/'dataset'
    for fn in ('vocab.json','sparse-vocab.json','sparse-scale.npz'):shutil.copy2(dataset/fn,d/fn)
    roots['neural']['sha256']=hashes(d)
    if rank(blend)<min(rank(cl),rank(nn)):
        for k in ('word','char'):
            allocate('blend-'+k,dict(name=blend[k],origin='lexical'),a.run/'lexical'/blend[k],('model.json','vocab.json','weights.npz'))
        roots['blend']=dict(candidate=blend,components=['blend-word','blend-char'])
    data_hashes=dict(official_test=TEST_SHA256,train=sha256(a.train_file))
    pseudo_keys=a.run/'pseudo'/'local-selected-content-hashes.json'
    if pseudo_keys.exists():data_hashes['local_selected_pseudo_keys']=sha256(pseudo_keys)
    parent=Path(__file__).parent
    f=dict(frozen_at_utc=utc(),revision=REVISION,models=roots,input_sha256=data_hashes,
           eval_config_sha256=sha256(a.config),split_config_sha256=sha256(a.split_config),
           source_sha256={name:sha256(parent/name) for name in MODULES},
           reports_sha256={str(q.relative_to(a.run)):sha256(q) for q in (lr,pr,nr,sr,oof,sf)},
           scope='official full IMDb review test only; original SST historical test not opened')
    put_json(dest,f); print('frozen',sha256(dest),[(name,m['candidate']['name'],m['candidate'].get('dev',{}).get('accuracy')) for name,m in roots.items()],flush=True)


def verify(a,f):
    for n,h in f['reports_sha256'].items():
        if sha256(a.run/n)!=h:raise ValueError('Development report changed')
    for n,h in f['source_sha256'].items():
        if sha256(Path(__file__).parent/n)!=h:raise ValueError('Frozen evaluator/model code changed')
    if f['eval_config_sha256']!=sha256(a.config) or f['split_config_sha256']!=sha256(a.split_config) or f['input_sha256']['train']!=sha256(a.train_file) or f['input_sha256']['official_test']!=TEST_SHA256:
        raise ValueError('Frozen data/protocol changed')
    for n,q in f['models'].items():
        if 'sha256' in q and q['sha256']!=hashes(a.out/'bundles'/n):raise ValueError('Frozen model files changed')


def grouped_delta(y,p,q,g,seed,n):
    lhs=(p>0)==y; rhs=(q>0)==y
    n_groups=int(np.max(g))+1
    numerator=np.bincount(g,weights=lhs.astype(float)-rhs.astype(float),minlength=n_groups)
    denom=np.bincount(g,minlength=n_groups)
    rng=np.random.default_rng(seed); draws=[]
    for j in range(0,n,48):
        b=rng.integers(n_groups,size=(min(48,n-j),n_groups),dtype=np.int32)
        draws.extend(np.sum(numerator[b],axis=1)/np.sum(denom[b],axis=1))
    return dict(delta=float(np.mean(lhs)-np.mean(rhs)),groups=n_groups,
                bootstrap_95=np.quantile(draws,[.025,.975]).tolist(),only_a_correct=int((lhs&~rhs).sum()),only_b_correct=int((~lhs&rhs).sum()))


def evaluate(a):
    started=time.monotonic(); protocol=get_json(a.config); p=a.out/'freeze.json'; f=get_json(p); verify(a,f); fp=sha256(p)
    marker=a.out/'official-test-opened.json'; report=a.out/'official-test-report.json'
    if report.exists():raise ValueError('Official evaluation already complete')
    if not marker.exists():
        if (a.test_dir/TEST).exists():raise ValueError('Holdout file present without authorized marker')
        with marker.open('x') as fd:json.dump(dict(freeze_sha256=fp,opened_at_utc=utc()),fd)
    elif get_json(marker)['freeze_sha256']!=fp:raise ValueError('Different freeze already opened test')
    fetch_files(a.test_dir,BASE,{TEST:TEST_SHA256}); ta=pq.read_table(a.test_dir/TEST,columns=['text','label']); x=ta['text'].to_pylist(); y=np.asarray(ta['label'].to_pylist(),dtype=np.int8)
    if len(x)!=25000 or np.bincount(y).tolist()!=[12500,12500]:raise ValueError('Unexpected official test rows')
    pred={}; scores=a.out/'local-test-scores'; scores.mkdir(exist_ok=True)
    for k in ('classical','neural','blend-word','blend-char'):
        if k not in f['models']:continue
        existing=scores/(k+'.npz')
        if existing.exists():
            with np.load(existing,allow_pickle=False) as z:
                if str(z['freeze'])!=fp:raise ValueError('Predictions belong to a different freeze')
                pred[k]=z['scores'].copy()
        else:
            fn=score_bundle if k=='neural' else score_model; stream=[]
            for j in range(0,len(x),400):
                stream.append(fn(a.out/'bundles'/k,x[j:j+400]))
                if j and (j//400)%20==0:print('official',k,j,'/',len(x),flush=True)
            pred[k]=np.concatenate(stream); tmp=existing.with_suffix('.part.npz'); np.savez_compressed(tmp,scores=pred[k],freeze=fp);tmp.replace(existing)
        if pred[k].shape!=y.shape or not np.isfinite(pred[k]).all():raise ValueError('Invalid model margins')
        print('evaluated',k,len(pred[k]),flush=True)
    if 'blend' in f['models']:
        c=f['models']['blend']['candidate']['char_fraction']; pred['blend']=(1-c)*pred.pop('blend-word')+c*pred.pop('blend-char')
    ta,ty=read_train(a.train_file); fii,vii,_=split_groups(ta,ty,get_json(a.split_config)); fit={key(ta[i]) for i in fii}; dv={key(ta[i]) for i in vii}
    pseudo_path=a.run/'pseudo'/'local-selected-content-hashes.json'; pseudo=set()
    if 'local_selected_pseudo_keys' in f['input_sha256']:
        if sha256(pseudo_path)!=f['input_sha256']['local_selected_pseudo_keys']:raise ValueError('Pseudo inclusion list changed')
        pseudo=set(get_json(pseudo_path))
    keys=[key(t) for t in x]; _,g=np.unique(keys,return_inverse=True)
    intersect=np.array([k in fit or k in dv or k in pseudo for k in keys]); w=np.array([len(t.split()) for t in x]); lo,hi=protocol['slice_bounds_words']
    slices={'at_most_128_words':w<=lo,'129_to_320_words':(w>lo)&(w<=hi),'over_320_words':w>hi,'no_exact_known_overlap':~intersect}
    summary={n:dict(all_rows=metrics(y,p),slices={k:metrics(y[ix],p[ix]) for k,ix in slices.items() if ix.any()}) for n,p in pred.items()}
    audit=dict(fit_overlap_rows=sum(k in fit for k in keys),dev_overlap_rows=sum(k in dv for k in keys),pseudo_overlap_rows=sum(k in pseudo for k in keys),test_exact_groups=int(g.max())+1,all_rows_primary=True)
    out=dict(freeze_sha256=fp,heldout_digest=TEST_SHA256,models=summary,audit=audit,paired_neural_minus_classical=grouped_delta(y,pred['neural'],pred['classical'],g,protocol['bootstrap_seed'],protocol['bootstrap_replicates']),wall_seconds=time.monotonic()-started)
    put_json(report,out); print(json.dumps(out),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','test'))
    for n in ('run','train-file','test-dir','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-imdb-eval-v1.json'));p.add_argument('--split-config',type=Path,default=Path('configs/research-imdb-v1.json'))
    a=p.parse_args(); cpu(1)
    with threadpool_limits(limits=1):(freeze if a.action=='freeze' else evaluate)(a)


if __name__=='__main__':main()

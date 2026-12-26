"""Matched review-level self-training vs reweighting, using pinned IMDb unsupervised only."""
import argparse
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import vstack
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .data import sha256
from .research_imdb import cleaned,complete,key,metrics,read_train,save_model,split_groups,vec_for,weight
from .util import get_json,put_json

FILE='unsupervised-00000-of-00001.parquet'
UNLABELED_SHA='74d14fbfcbb39fb7d299c38ca9f0ae6d231bf97108da85d620027ba437b6d52e'


def load_unlabeled(path,excludes):
    if path.name!=FILE or sha256(path)!=UNLABELED_SHA:raise ValueError('Expected pinned unlabeled IMDb shard')
    t=pq.read_table(path,columns=['text','label']); out=[]; seen=set(excludes)
    if t.num_rows!=50000 or t['label'].unique().to_pylist()!=[-1]:raise ValueError('Unexpected unlabeled membership')
    for doc in t['text'].to_pylist():
        k=key(doc)
        if k not in seen:out.append(cleaned(doc)); seen.add(k)
    return out


def indices(scores,cfg):
    selected=[]
    for s in (-1,1):
        ix=np.flatnonzero(scores*s>=cfg['min_abs_margin'])
        ix=ix[np.argsort(-scores[ix]*s,kind='stable')][:cfg['max_per_class']]
        selected.append(ix)
    n=min(map(len,selected))
    return None if n<cfg['min_per_class'] else np.r_[selected[0][:n],selected[1][:n]]


def run(a):
    started=time.monotonic(); cfg=get_json(a.config); sp=get_json(a.split_config); a.out.mkdir(parents=True,exist_ok=True)
    report=get_json(a.lexical/'lexical-report.json'); word=min((r for r in report['runs'] if r['feature']=='word'),key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['name']))
    base=a.lexical/word['name']; assert complete(base)
    lock=dict(source=sha256(Path(__file__)),config=sha256(a.config),split=sha256(a.split_config),teacher=sha256(base/'done.json'),pool=UNLABELED_SHA)
    lp=a.out/'lock.json'
    if lp.exists() and get_json(lp)!=lock:raise ValueError('Changed pseudo-labeling study')
    put_json(lp,lock)
    t,y=read_train(a.train_file); fi,vi,audit=split_groups(t,y,sp); pool=load_unlabeled(a.unlabeled,{key(s) for s in t}); t=[cleaned(s) for s in t]
    v=vec_for(word['view'],vocab=get_json(base/'vocab.json'))
    with np.load(base/'weights.npz',allow_pickle=False) as p:s=p['scales']; coef=p['coef']; bias=p['bias']
    pred=[]; bs=cfg['unlabeled_batch']
    for j in range(0,len(pool),bs):
        pred.extend((weight(v.transform(pool[j:j+bs]),s,word['mode'])@coef+bias).ravel().tolist())
        if j and (j//bs)%20==0: print('unlabeled reviewed',j,'/',len(pool),flush=True)
    scores=np.asarray(pred); ix=indices(scores,cfg)
    if ix is None:
        put_json(a.out/'report.json',dict(lock=lock,skipped='insufficient confident documents on both sides',pool_rows=len(pool)));return
    aug_y=(scores[ix]>0).astype(np.int8); print('pseudo selected',len(ix),'balanced rows',flush=True)
    put_json(a.out/'local-selected-content-hashes.json', sorted(key(pool[i]) for i in ix))
    tx=weight(v.transform([t[i] for i in fi]),s,word['mode']); dx=weight(v.transform([t[i] for i in vi]),s,word['mode'])
    px=weight(v.transform([pool[i] for i in ix]),s,word['mode']); rng=np.random.default_rng(cfg['replacement_seed'])
    replay=np.r_[tuple(rng.choice(np.flatnonzero(y[fi]==j),size=sum(aug_y==j),replace=True) for j in (0,1))]
    result=[]
    for name,data in zip(cfg['variants'],(tx[replay],px)):
        dest=a.out/name
        if not complete(dest):
            start=time.monotonic()
            m=LogisticRegression(solver='liblinear',C=word['C'],random_state=17,max_iter=1000,tol=1e-5).fit(
                vstack((tx,data),format='csr'),np.r_[y[fi],aug_y],sample_weight=np.r_[np.ones(len(fi)),np.full(len(aug_y),cfg['pseudo_weight'])])
            p=m.decision_function(dx)
            meta=dict(name=name,feature='word',view=word['view'],mode=word['mode'],C=word['C'],dev=metrics(y[vi],p),iterations=int(m.n_iter_[0]),fit_seconds=time.monotonic()-start)
            save_model(dest,meta,v,s,m,p)
        r=get_json(dest/'model.json'); result.append(r); print(name,r['dev']['accuracy'],flush=True)
    put_json(a.out/'report.json',dict(lock=lock,split=audit,base=word,runs=result,pool_rows=len(pool),accepted=len(ix),
                  margin_worst=float(np.min(np.abs(scores[ix]))),augmentation_weight=cfg['pseudo_weight'],elapsed_seconds=time.monotonic()-started,test_opened=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('train-file','unlabeled','lexical','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-imdb-pseudo-v1.json'))
    p.add_argument('--split-config',type=Path,default=Path('configs/research-imdb-v1.json'))
    a=p.parse_args()
    with threadpool_limits(limits=get_json(a.split_config)['threads']):run(a)


if __name__=='__main__':main()

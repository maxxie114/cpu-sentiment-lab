"""Independent full-review IMDb development; no evaluation command in round one."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .data import sha256
from .util import get_json, put_json

REVISION = 'e6281661ce1c48d982bc483cf8a173c1bbeb5d31'
TRAIN_FILE = 'train-00000-of-00001.parquet'
TRAIN_SHA256 = 'db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c'
TEST_SHA256 = 'b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
TOKENS = re.compile(r"[^\W_]+(?:'[^\W_]+)*|[!?,.;:…]", re.UNICODE)
NEGATE = frozenset(('not','never','no','none','nothing','neither','nor','hardly','without','cannot'))
END_NEG = frozenset(('!','?',',','.',';',':','…','but','however','although','yet'))


def cleaned(text):
    text=html.unescape(text)
    text=re.sub(r'<br\s*/?>',' ',text,flags=re.I)
    text=unicodedata.normalize('NFKC', text).casefold().replace('’',"'")
    return ' '.join(text.split())


def key(text):
    return hashlib.sha256(cleaned(text).encode()).hexdigest()


def tokens(text, neg=False):
    words=TOKENS.findall(text)
    if not neg:
        return words
    carry=0
    out=[]
    for w in words:
        if w in END_NEG:
            carry=0
        if w in NEGATE or w.endswith("n't"):
            out.append(w); carry=5
        elif carry:
            out.append('NEG_'+w); carry-=1
        else:
            out.append(w)
    return out


def neg_tokens(text):
    return tokens(text, True)


def read_train(p):
    if p.name != TRAIN_FILE or sha256(p) != TRAIN_SHA256:
        raise ValueError('Only the pinned official training shard may enter development')
    t=pq.read_table(p,columns=['text','label'])
    x=t['text'].to_pylist(); y=np.asarray(t['label'].to_pylist(),dtype=np.int8)
    if len(x)!=25000 or not np.array_equal(np.bincount(y),[12500,12500]):
        raise ValueError('Unexpected IMDb train shape or labels')
    return x,y


def split_groups(text,y,cfg):
    if len(text)!=len(y):raise ValueError('Text/label length mismatch')
    groups=defaultdict(list)
    for i,s in enumerate(text):groups[key(s)].append(i)
    train=[]; dev=[]; conflicting=0
    for k,ids in sorted(groups.items()):
        confusing=len({int(y[i]) for i in ids})>1
        conflicting+=int(confusing)
        h=hashlib.sha256((cfg['split_salt']+'\0'+k).encode()).digest()
        target=dev if int.from_bytes(h[:8],'big')%cfg['buckets']<cfg['dev_buckets'] else train
        target.extend(ids)
    return np.array(sorted(train)),np.array(sorted(dev)),dict(unique_groups=len(groups),
       duplicate_groups=sum(len(ids)>1 for ids in groups.values()),conflicting_groups=conflicting,
       n=len(text),train=len(train),dev=len(dev),
       train_class_counts=np.bincount(y[train],minlength=2).tolist(),dev_class_counts=np.bincount(y[dev],minlength=2).tolist(),
       train_row_indices_sha256=hashlib.sha256(json.dumps(sorted(train)).encode()).hexdigest(),
       dev_row_indices_sha256=hashlib.sha256(json.dumps(sorted(dev)).encode()).hexdigest())


def vec_for(view,limit=None,vocab=None):
    if view=='char':
        return CountVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=limit,vocabulary=vocab,dtype=np.float32)
    return CountVectorizer(tokenizer=neg_tokens if view=='nbneg' else tokens,token_pattern=None,lowercase=False,
                           ngram_range=(1,3),min_df=2,max_features=limit,vocabulary=vocab,dtype=np.float32)


def scaler(x,y,mode):
    if mode=='tfidf':
        df=np.bincount(x.indices,minlength=x.shape[1]); return (1+np.log((len(y)+1)/(df+1))).astype(np.float32)
    present=x.copy(); present.data.fill(1.)
    sums=[np.asarray(present[y==label].sum(axis=0)).ravel() for label in (0,1)]
    return np.clip(np.log((1+sums[1])/(1+sums[0])) + math.log((sum(y==0)+2)/(sum(y==1)+2)),-5,5).astype(np.float32)


def weight(x,scales,mode):
    x=x.copy()
    if mode=='tfidf':np.log(x.data,out=x.data); x.data+=1
    else:x.data.fill(1.)
    x.data*=scales[x.indices]
    return normalize(x,copy=False)


def metrics(labels,scores):
    labels=np.asarray(labels); scores=np.asarray(scores); pred=scores>0
    hits=int(np.sum(pred==labels)); n=len(labels); z=1.96; p=hits/n
    mid=(p+z*z/(2*n))/(1+z*z/n); radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    conf=[[int(np.sum((labels==a)&(pred==b))) for b in (0,1)] for a in (0,1)]
    return dict(n=n,correct=hits,accuracy=p,loss=float(np.mean(np.logaddexp(0,scores)-labels*scores)),
                wilson_95=[mid-radius,mid+radius],confusion=conf)


def score_model(model,texts):
    m=get_json(model/'model.json')
    v=get_json(model/'vocab.json'); z=np.load(model/'weights.npz',allow_pickle=False)
    if sorted(v.values())!=list(range(len(v))) or len(v)!=len(z['scales']) or len(v)!=len(z['coef']):
        raise ValueError('Mismatched lexical bundle')
    x=vec_for(m['view'],vocab=v).transform([cleaned(t) for t in texts])
    return np.asarray(weight(x,z['scales'],m['mode'])@z['coef']+z['bias']).ravel()


def save_model(dest,meta,v,scales,m,dev_scores):
    dest.mkdir(parents=True,exist_ok=True)
    put_json(dest/'model.json',meta); put_json(dest/'vocab.json',{k:int(i) for k,i in v.vocabulary_.items()})
    for name,vals in [('weights',dict(scales=scales,coef=m.coef_.ravel(),bias=m.intercept_)),('dev-scores',dict(margins=dev_scores))]:
        tmp=dest/(name+'.part.npz'); np.savez_compressed(tmp,**vals); os.replace(tmp,dest/(name+'.npz'))
    put_json(dest/'done.json',dict(files={name:sha256(dest/name) for name in ('model.json','vocab.json','weights.npz','dev-scores.npz')}))


def complete(dest):
    p=dest/'done.json'
    if not p.exists():return False
    if any(sha256(dest/n)!=h for n,h in get_json(p)['files'].items()):raise ValueError('Completed checkpoint changed')
    return True


def dev_fit(a):
    start=time.monotonic(); a.out.mkdir(parents=True,exist_ok=True)
    cfg=get_json(a.config)
    lock=dict(module=sha256(Path(__file__)),config=sha256(a.config),train=TRAIN_SHA256,revision=REVISION)
    lp=a.out/'lexical-lock.json'
    if lp.exists() and get_json(lp)!=lock:raise ValueError('Incompatible lexical resume')
    put_json(lp,lock)
    t,y=read_train(a.train_file); fi,vi,audit=split_groups(t,y,cfg); put_json(a.out/'split-audit.json',audit)
    train=[cleaned(t[i]) for i in fi]; val=[cleaned(t[i]) for i in vi]; yt=y[fi]; yv=y[vi]
    del t
    rows=[]
    specs=[('word',m) for m in cfg['word_views']]+[('char',m) for m in cfg['char_views']]
    for feature,mode in specs:
        view=mode if feature=='word' else feature
        names=[f'{feature}-{mode}-c{c:g}' for c in cfg['fit_c']]
        ready=[complete(a.out/n) for n in names]
        if not all(ready):
            t0=time.monotonic(); print('vectorize',feature,mode,flush=True)
            v=vec_for(view,cfg[feature+'_features']); tr=v.fit_transform(train); dv=v.transform(val); s=scaler(tr,yt,mode)
            x=weight(tr,s,mode); xt=weight(dv,s,mode); del tr,dv
            print('vectorized',feature,mode,len(v.vocabulary_),x.nnz,round(time.monotonic()-t0,2),flush=True)
        for n,c,done in zip(names,cfg['fit_c'],ready):
            dest=a.out/n
            if not done:
                t0=time.monotonic(); m=LogisticRegression(solver='liblinear',C=c,random_state=17,max_iter=1000,tol=1e-5).fit(x,yt)
                p=m.decision_function(xt)
                meta=dict(name=n,feature=feature,view=view,mode=mode,C=c,dev=metrics(yv,p),iterations=int(m.n_iter_[0]),fit_seconds=time.monotonic()-t0)
                save_model(dest,meta,v,s,m,p)
                print('fit',n,meta['dev']['accuracy'],meta['fit_seconds'],flush=True)
            rows.append(get_json(dest/'model.json'))
        if not all(ready):del x,xt,v,s
    # Only best single model within each view family defines the predeclared margin blends.
    win=lambda family:min((r for r in rows if r['feature']==family),key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['name']))
    w=win('word'); c=win('char')
    def margins(r):
        with np.load(a.out/r['name']/'dev-scores.npz',allow_pickle=False) as z:return z['margins'].copy()
    wp=margins(w); cp=margins(c)
    blends=[dict(name=f'lexical-blend-char-{s:.2f}',char_fraction=s,word=w['name'],char=c['name'],dev=metrics(yv,(1-s)*wp+s*cp)) for s in cfg['joint_char_scale']]
    report=dict(lock=lock,audit=audit,runs=rows,blends=blends,
        best=min(rows+blends,key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['name'])),this_invocation_seconds=time.monotonic()-start,
        test_opened=False)
    put_json(a.out/'lexical-report.json',report)
    print('DEV BEST',json.dumps(report['best']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train-file',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-imdb-v1.json'))
    a=p.parse_args()
    with threadpool_limits(limits=get_json(a.config)['threads']):dev_fit(a)


if __name__=='__main__':main()

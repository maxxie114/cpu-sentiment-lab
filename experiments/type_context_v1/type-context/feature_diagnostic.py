"""Training-cache-only feature diagnostics, no model or dev/test loader.

Global and type-only centroids are fit in the other folds. The target directions
are exactly those seen after fp16 caching and projection, not full teacher states.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
LOCK='a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'
CLEAN=66215
V=30522
RANK=96


def check(ok,why):
    if not ok:raise ValueError(why)


def verify(p,h):
    check(p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h,'asset: '+p.name)
    return p


def read(path,expected):return json.loads(verify(path,expected).read_bytes())


def array(folder,record,k):
    return np.load(verify(folder/(k+'.npy'),record['arrays'][k]),allow_pickle=False,mmap_mode='r')


def prepare(cache):
    manifest=read(cache/'manifest.json',MANIFEST);check(manifest['lock']==LOCK,'input provenance')
    base=cache/'base';rec=read(base/'record.json',manifest['base']);check(rec['identity']['cache']==LOCK,'base provenance')
    x=array(base,rec,'tokens')[:CLEAN];lengths=array(base,rec,'lengths')[:CLEAN];roots=array(base,rec,'root_ix')
    check(x.shape==(CLEAN,64) and lengths.shape==(CLEAN,) and x.dtype==np.int32 and int(x.max())<V and x.min()==0,'layout')
    check(np.all((x!=0).sum(axis=1)==lengths) and np.all(x[:,0]==101) and np.all(x[np.arange(CLEAN),lengths-1]==102),'boundaries')
    check(len(set(roots.tolist()))==6047 and min(roots)>=0 and max(roots)<CLEAN,'root indices')
    isroot=np.zeros(CLEAN,dtype=bool);isroot[roots]=True
    folds=np.asarray([fold(s[:l]) for s,l in zip(x,lengths)],dtype=np.uint8)
    blocks=[];start=0
    for j,h in enumerate(manifest['parts']):
        if start>=CLEAN:break
        d=cache/f'part-{j:03d}';r=read(d/'record.json',h);q=r['identity'];end=min(CLEAN,q['end'])
        check(q['begin']==start<end and q['cache']==LOCK,'shard layout')
        features=array(d,r,'features');logits=array(d,r,'logits')[:end-start]
        size=int(lengths[start:end].sum());feat=features[:size]
        check(feat.shape==(size,2,RANK) and logits.shape==(end-start,2) and feat.dtype==np.float16 and
              np.isfinite(feat).all() and np.isfinite(logits).all(),'features')
        blocks.append((start,end,feat,logits));start=end
    check(start==CLEAN,'clean coverage')
    return x,lengths,folds,isroot,blocks


def fold(seq):
    return int.from_bytes(hashlib.sha256(b'type-audit-v1\0'+np.asarray(seq,dtype='<i4').tobytes()).digest()[:8],'little')%5


def normalize(z):
    norm=np.sqrt(np.sum(z*z,axis=-1,keepdims=True))
    return z/np.maximum(norm,1e-12)


def pieces(roster):
    x,lens,folds,isroot,blocks=roster
    for start,end,z,logits in blocks:
        widths=lens[start:end];at=np.arange(x.shape[1])[None,:];mask=(at<widths[:,None]);ids=x[start:end][mask].astype(np.int64)
        check(len(ids)==len(z),'ragged alignment')
        roles=(at>0)&(at<widths[:,None]-1);keep=roles[mask]
        cls=at.repeat(len(widths),axis=0)[mask]==0;sign=(logits[:,1]>logits[:,0]).astype(np.int64)
        yield ids,np.repeat(folds[start:end],widths),np.repeat(isroot[start:end],widths),np.repeat(sign,widths),keep,cls,normalize(z.astype(np.float32))


def add(table,ids,z):
    # Pool locally in float64, accumulating all occurrences in each clean row once.
    idx=np.argsort(ids,kind='stable');keys=ids[idx];rows=np.r_[0,np.flatnonzero(np.diff(keys))+1]
    table[keys[rows]]+=np.add.reduceat(z[idx],rows,axis=0,dtype=np.float64)


def pooling(roster):
    sums=np.zeros((V,2,RANK),np.float64);counts=np.zeros(V,np.int64)
    for ids,_,_,_,keep,_,z in pieces(roster):
        ids=ids[keep];add(sums,ids,z[keep]);counts+=np.bincount(ids,minlength=V)
    return sums,counts


def shrink(sums,counts):
    check(sums.ndim==3 and counts.shape==(len(sums),) and counts.dtype.kind in 'iu' and np.all(counts>=0),'table shape')
    check(np.isfinite(sums).all() and np.all(np.linalg.norm(sums,axis=-1)<=counts[:,None]+1e-5*np.maximum(counts[:,None],1)),'direction bound')
    return np.asarray(.90*sums/(counts[:,None,None]+16.),dtype='<f4')


def compare(z,ids,sign,folds,train):
    # This function consumes already normalized vectors. Rows must come from one held fold.
    check(len(set(folds.tolist()))==1,'mixed check folds')
    typ=ids;tag=2*ids+sign
    raw=train.reshape(-1,2,2,z.shape[-1]);bytype=raw.sum(1)
    common=bytype.sum(0)
    def fallback(a,b):return np.where(np.linalg.norm(a,axis=-1,keepdims=True)>1e-6,a,b)
    constant=normalize(common)
    keys=fallback(bytype[typ],common);both=fallback(train[tag],keys)
    # Additional role-matched baseline, not dependent on the current word identity.
    content_common=common-bytype[101]-bytype[102]
    roles=np.broadcast_to(normalize(content_common),z.shape).copy()
    for special in (101,102):roles[ids==special]=normalize(bytype[special])
    refs=[constant,normalize(keys),normalize(both),roles]
    return np.clip(np.stack([(z*q).sum(-1) for q in refs],axis=1),-1.,1.)


def analyze(roster):
    x,lens,folds,isroot,blocks=roster
    # Explicit fold separation: don't subtract a target from a rounded full table.
    byfold=np.zeros((5,2*V,2,RANK),dtype=np.float64)
    for ids,groups,_,sig,_,_,z in pieces(roster):
        for j in range(5):
            sel=groups==j
            if sel.any():add(byfold[j],2*ids[sel]+sig[sel],z[sel])
    sums,counts=pooling(roster);delta=shrink(sums,counts)
    check(np.all(delta[[0,101,102]]==0),'special token collision')
    scores={};tokens={};newcos={}
    for j in range(5):
        train=sum(byfold[k] for k in range(5) if k!=j)
        for ids,groups,roots,sig,content,cls,z in pieces(roster):
            ix=groups==j
            if not ix.any():continue
            use=ids[ix];v=z[ix];m=content[ix];c=cls[ix];rr=roots[ix]
            sims=compare(v,use,sig[ix],groups[ix],train)
            # Layer 3 content tokens only; the rest are bitwise unchanged in the treatment.
            angle=np.ones((len(use),2),np.float64)
            original=v[m,0].astype(np.float64)
            alt=(v[m,0]-delta[use[m],0]).astype(np.float64)
            angle[m,0]=np.clip((normalize(original)*normalize(alt)).sum(-1),-1.,1.)
            for name,sel in [('all_positions',np.ones(len(use),bool)),('content',m),('cls',c),('root_content',m&rr),('root_cls',c&rr)]:
                scores[name]=scores.get(name,0)+sims[sel].sum(0,dtype=np.float64);tokens[name]=tokens.get(name,0)+int(sel.sum())
                newcos[name]=newcos.get(name,0)+angle[sel].sum(0,dtype=np.float64)
        del train
    summary={}
    for name,matrix in scores.items():
        a=matrix/tokens[name];summary[name]=dict(n=tokens[name],global_mean=a[0].tolist(),type_mean=a[1].tolist(),
          type_and_teacher_sign=a[2].tolist(),role_mean=a[3].tolist(),original_vs_proposed=(newcos[name]/tokens[name]).tolist())
    return dict(scope='Training only, no model inference or performance estimate. Teacher sign is privileged diagnostic information, not a student prediction.',
          manifest=MANIFEST,rows=CLEAN,fold_rows=np.bincount(folds,minlength=5).tolist(),projections=[3,6],rank=RANK,
          type_count=int((counts>0).sum()),token_count=int(counts.sum()),
          table_sha256=hashlib.sha256(delta[:,0,:].copy().tobytes()).hexdigest(),counts_sha256=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
          max_shift_norm=float(np.linalg.norm(delta[:,0,:],axis=-1).max()),metrics=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=analyze(prepare(a.cache))
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2))

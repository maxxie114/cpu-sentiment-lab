"""Rebuild the primary contrast with list-based pooling and a separate centered SVD solver."""
import argparse,hashlib,json,struct,resource,time
from pathlib import Path
import numpy as np
from scipy.linalg import svd
from safetensors.numpy import load_file

PIN='2c9992278ecf50838f034327806b11e006e2584587e811677f92b6c265f3d584'

def need(b,why):
    if not b:raise ValueError(why)

def h(f):
    hasher=hashlib.sha256()
    with f.open('rb') as data:
        for b in iter(lambda:data.read(2**19),b''):hasher.update(b)
    return hasher.hexdigest()

def solve(x,y,omit):
    train=x[~omit];xbar=np.mean(train,axis=0);a=train-xbar;b=y[~omit].astype('f8')*2-1
    u,s,v=svd(a,full_matrices=False,check_finite=True,lapack_driver='gesdd');penalty=(s@s)/1024
    co=v.T@((s/(s*s+penalty))*(u.T@(b-b.mean())))
    return (x[omit]-xbar)@co+b.mean(),float(penalty)

def run(a):
    tic=time.monotonic();need(h(a.aggregate)==PIN,'aggregate');r=json.loads(a.aggregate.read_bytes());need(h(a.teacher)==r['teacher'],'teacher')
    base=a.cache/'base';need(h(base/'record.json')=='7f42e5ba09af1877d9ae416a915542aeec373219954807e3a276d31398d4023d','base');hashes=json.loads((base/'record.json').read_bytes())['arrays']
    def arr(k):
        p=base/(k+'.npy');need(h(p)==hashes[k],'cache array');return np.load(p,allow_pickle=False)
    ids=arr('root_ix');y=arr('gold')[ids].astype(int);bags=[];f=[]
    for row in arr('tokens')[ids]:
        b=[int(i) for i in row if i>=104];bags.append(b);data=struct.pack('<'+'I'*len(b),*sorted(b));f.append(int(hashlib.sha256(b'lexical-readout-v1:'+data).hexdigest()[:16],16)%5)
    need(hashlib.sha256(bytes(f)).hexdigest()==r['fold_order_hash'],'fold identity');f=np.array(f)
    raw=load_file(str(a.teacher))['distilbert.embeddings.word_embeddings.weight'];w=raw.astype('f8');del raw;w-=w.mean(axis=0)
    # Float64 eigenbasis, not the float32 PyTorch basis or persisted half-precision table.
    l,V=np.linalg.eigh(w.T@w);frac=float(l[-256:].sum()/l.sum());need(abs(frac-r['projection']['variance_retained'])<1e-5,'PCA variance')
    rows=np.stack([np.sum(w[b],axis=0)/len(b)**.5 for b in bags]);full={};out={}
    for tag,x in [('leading',rows@V[:,-256:]),('full',rows),('rounded',None)]:
        if x is None:
            a16=arr('types').astype('f8');x=np.stack([a16[b].sum(axis=0)/len(b)**.5 for b in bags])
        pred=np.zeros(len(y));gaps=[]
        for k in range(5):
            test=f==k;pred[test],p=solve(x,y,test);gaps.append(abs(p/r['views'][tag]['penalty'][k]-1.))
        hit=(pred>0)==y;full[tag]=hit;fixed=int((hit&~full['leading']).sum());lost=int((~hit&full['leading']).sum());score=r['views'][tag];sse=float(((pred-(2*y-1))**2).sum());out[tag]=dict(correct=int(hit.sum()),fixed=fixed,lost=lost,max_relative_penalty_error=max(gaps),sse_error=abs(score['total']['sse']-sse),by_fold=[int(hit[f==k].sum()) for k in range(5)])
        print(tag,out[tag],flush=True)
        for key in ('correct','fixed','lost'):need(out[tag][key]==score['total'][key],'counts')
        need(out[tag]['by_fold']==[q['correct'] for q in score['folds']],'fold counts')
        need(max(gaps)<1.e-5 and out[tag]['sse_error']/len(y)<1.e-5,'reduction error')
    return dict(aggregate=PIN,checks=out,variance_retained=frac,folds=5,wall_s=time.monotonic()-tic,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','teacher','aggregate','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=run(a)
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False,sort_keys=True);f.write('\n')
    print(h(a.out),result['wall_s'],result['peak_mib'])

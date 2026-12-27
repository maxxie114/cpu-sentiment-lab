"""Private-operator diagnostic. Read training records and token tables only. No inference."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cosine_similarity

LOCKS={'replay':('7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920','39ee9553a4c8c1fe9592e0542aa49afd9e9035e53d0799db3d5b7cb4b49eee08'),
       'context':('0797810f9223f9051acb62d4b7987ea12702ce7931b751e3ccf11b1cae4497be','23259b37a82da1fbb8018b0726358908c61eb13179c87a95e9addc0a4c5c20bf')}
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
STEPS=(230,690,1380,2760,4830,5082)
BANDS=('absent','1-3','4-100','101+')
SEEDS=(503,509,521)

def check(ok,why):
    if not ok:raise ValueError(why)

def sha(f):
    check(f.is_file() and f.absolute()==f.resolve(),'noncanonical input')
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def bound(f,key):
    check(sha(f)==key,'pin: '+f.name);return json.loads(f.read_bytes())

def bands(freq):
    check(freq.ndim==1 and len(freq)>104 and np.issubdtype(freq.dtype,np.integer) and min(freq)>=0,'frequencies')
    ids=np.arange(len(freq))>=104
    return {k:np.flatnonzero(ids & b) for k,b in zip(BANDS,[freq==0,(freq>=1)&(freq<=3),(freq>3)&(freq<=100),freq>100])}

def anchors(seq,length,y):
    check(len(seq)==len(length)==len(y) and np.isin(y,[0,1]).all(),'training arrays')
    z={}
    for i in np.flatnonzero(length==3):
        w=int(seq[i,1]);check(w>=104 and seq[i,0]==101 and seq[i,2]==102,'special')
        check(z.setdefault(w,int(y[i]))==y[i],'conflicting single-piece training labels')
    return np.array(sorted(z)),np.array([z[w] for w in sorted(z)])

def neighbours(x,y):
    # Different type IDs only. Float64; deterministic lowest-ID break for ties.
    x=np.asarray(x,dtype=np.float64);n=len(x);norm=np.linalg.norm(x,axis=1)
    check(n==len(y) and n>=2 and np.isfinite(x).all() and (norm>0).all() and set(y)=={0,1},'neighbour inputs')
    x=x/norm[:,None];m=np.zeros((2,2),dtype=np.int64);top=[]
    for a in range(0,n,256):
        sim=x[a:a+256]@x.T;ix=np.arange(len(sim));sim[ix,ix+a]=-np.inf;j=sim.argmax(1)
        check((j!=ix+a).all(),'self');np.add.at(m,(y[ix+a],y[j]),1);top.extend(sim[ix,j].tolist())
    sizes=m.sum(1)
    return dict(n=n,table=m.tolist(),same=int(m.trace()),agreement=float(m.trace()/n),
                uniform_other=float((sizes*(sizes-1)).sum()/(n*(n-1))),mean_max_cosine=math.fsum(top)/n)

def inputs(cache):
    m=bound(cache/'manifest.json',MANIFEST);base=cache/'base';b=bound(base/'record.json',m['base']);a={}
    for name in ['tokens','lengths','gold','types']:
        file=base/(name+'.npy');check(sha(file)==b['arrays'][name],'base hash');a[name]=np.load(file,allow_pickle=False)
    n=66215;x=a['tokens'][:n];l=a['lengths'][:n];check(x.shape==(n,64) and a['types'].shape==(30522,256),'arrays')
    mask=(np.arange(64)[None,:]>0)&(np.arange(64)[None,:]<l[:,None]-1);valid=x[mask];check(min(valid)>=104 and max(valid)<30522,'content')
    freq=np.bincount(valid,minlength=30522);groups=bands(freq);check([len(i) for i in groups.values()]==[18873,1310,9320,915] and freq.sum()==745920,'inventory')
    ids,y=anchors(x,l,a['gold']);return torch.tensor(a['types'],dtype=torch.float32),freq,groups,ids,y

def alignment(w,t,freq,groups):
    check(w.ndim==2 and t.shape==w.shape and w.shape[0]==len(freq) and torch.isfinite(w).all() and torch.isfinite(t).all(),'geometry')
    c=cosine_similarity(w,t,dim=1).double().numpy();r=w.norm(dim=1).double().numpy()
    check(np.min(r[104:])>0 and t[104:].norm(dim=1).min()>0,'zero norm')
    result={}
    for k,ix in groups.items():
        # A deterministic shift, not a statistical permutation test.
        check(len(ix)>1,'band size');wrong=cosine_similarity(w[ix],t[np.roll(ix,1)],dim=1).double()
        result[k]=dict(cosine=float(c[ix].mean()),rotated=float(wrong.mean()),norm=float(r[ix].mean()),
                       by_position=None if not freq[ix].sum() else float(np.average(c[ix],weights=freq[ix])))
    return result

def passes(stats):
    s=np.array(stats,dtype=np.float64);check(s.shape==(5082,3) and np.isfinite(s).all() and (s>=0).all() and (s[:,2]>0).all(),'telemetry')
    result=[];lo=0
    for j,hi in enumerate([*range(690,4831,690),4893,4956,5019,5082]):
        loss,g,lr=s[lo:hi].T
        result.append(dict(step=hi,n=hi-lo,above_one=int((g>1).sum()),median_norm=float(np.median(g)),mean_loss=float(loss.mean()),
                           rate_sum=float(lr.sum()),mean_clip_factor=float(np.minimum(1.,1./(g+1e-6)).mean())))
        lo=hi
    return result

def timeline(run,method,seed,t,freq,g):
    pin,frozen=LOCKS[method];cfg=bound(run/'protocol.json',pin);fr=bound(run/'freeze.json',frozen)
    check(fr['protocol']==pin and fr['original_test_opened'] is False,'scope')
    name=f'{seed}-{method}';d=run/'arms'/name;end=fr['arms'][name];prev=None;records={}
    for step in cfg['checkpoints']:
        p=d/f'step-{step:04d}'/'record.json';row=json.loads(p.read_bytes())
        check(row['step']==step and row['previous']==prev and row['binding']==end['binding'] and row['initial']==end['initial'],'history')
        prev=sha(p);records[step]=row
    check(prev==end['history'] and end['steps']==5082 and set(STEPS)<=records.keys(),'terminal hash')
    table={};proof={}
    for step in STEPS:
        f=d/f'step-{step:04d}'/'state.pt';row=records[step];check(sha(f)==row['payload'],'payload')
        st=torch.load(f,map_location='cpu',mmap=True,weights_only=True)
        check(st['step']==step and st['binding']==end['binding'] and st['initial']==end['initial'] and len(st['stats'])==len(st['trace'])==step,'identity')
        check(digest(st['stats'])==row['diagnostics'] and digest(st['trace'])==row['trace'],'telemetry hash')
        table[str(step)]=alignment(st['student']['tokens.weight'],t,freq,g);proof[str(step)]=row['payload']
    for i,row in records.items():check(digest(st['trace'][:i])==row['trace'] and digest(st['stats'][:i])==row['diagnostics'],'prefix')
    check(end['trace']==digest(st['trace']),'final trace')
    return dict(alignment=table,passes=passes(st['stats']),snapshots=proof,history=prev,initial=end['initial'],trace=end['trace'],rates=digest([q[2] for q in st['stats']]))

def generate(a):
    t,f,g,ids,y=inputs(a.cache);pairs={}
    for seed in SEEDS:
        for method in LOCKS:
            pairs[f'{seed}-{method}']=timeline(getattr(a,method),method,seed,t,f,g)
        for k in ('initial','trace','rates'):check(pairs[f'{seed}-replay'][k]==pairs[f'{seed}-context'][k],'pair '+k)
    return dict(locks=LOCKS,manifest=MANIFEST,rows=66215,inventory={k:dict(types=len(ix),occurrences=int(f[ix].sum())) for k,ix in g.items()},
        single_piece=neighbours(t[ids].numpy(),y),arms=pairs,scope='Training cache and optimizer records only; no held data or model forward.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','replay','context','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    obj=generate(a)
    with a.out.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(sha(a.out),obj['inventory'],obj['single_piece'])

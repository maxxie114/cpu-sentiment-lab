"""Separate array-to-stimulus implementation; does not load a model or open a corpus split."""
from pathlib import Path
import numpy as np,hashlib,json,argparse

LOCK='21c75f111dca16ae0a0d107872da2ffef4985bb884b18c3534d79e35759f8a15'

def require(x):
    if not x:raise ValueError('roster disagreement')

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def key(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def build(cache,lock):
    require(sha(lock)==LOCK);q=json.loads(lock.read_bytes())['roster'];d=cache/'base';require(sha(d/'record.json')=='7f42e5ba09af1877d9ae416a915542aeec373219954807e3a276d31398d4023d');hashes=json.loads((d/'record.json').read_bytes())['arrays']
    def get(k):
        f=d/(k+'.npy');require(sha(f)==hashes[k]);return np.load(f,allow_pickle=False)
    y=get('gold');x=get('tokens');ls={};tokens={}
    for i in get('root_ix').tolist():
        content=[v for v in x[i].tolist() if v not in (0,101,102)]
        if content[-1] not in {999,1012}:continue
        w=content[:-1];n=len(w)
        if n not in range(5,28) or any(t in {1012,999,1029,2021,2348,2174,2664,1024,1025,2295,6168,2096} for t in w):continue
        ls.setdefault((n,int(y[i])),[]).append(i);tokens[i]=w
    priority=lambda k:(key(['clause-pair-v1',tokens[k]]),k);pairs=[]
    for n in range(5,28):pairs.extend(zip(sorted(ls.get((n,0),[]),key=priority),sorted(ls.get((n,1),[]),key=priority)))
    pairs.sort(key=lambda t:key(['clause-split-v1',tokens[t[0]],tokens[t[1]]]))
    used=[i for pair in pairs for i in pair];require(len(set(used))==len(used)==2834 and len(tokens)==q['candidates'] and key(used)==q['source_order']);z=[]
    for left,right in pairs:
        n=tokens[left];p=tokens[right];a=[101,*n,1010,2021,*p,1012,102];b=[101,*p,1010,2021,*n,1012,102];c=a.copy();d=b.copy();c[len(n)+2]=d[len(p)+2]=2348;z.extend([a,b,c,d])
    require(len(set(map(tuple,z)))==5668 and key(z[:1136])==q['reserved_digest'] and key(z[1136:])==q['training_digest'])
    return dict(protocol=LOCK,training_digest=key(z[1136:]),reserved_digest=key(z[:1136]),used_roots=len(used),unique_inputs=len(z),source_overlap=0)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('cache','lock','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();v=build(a.cache,a.lock)
    with a.out.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n')
    print(v)

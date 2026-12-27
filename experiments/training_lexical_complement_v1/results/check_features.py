"""Optional independent audit of fit-only feature selection, counts and private score identities. No optimization."""
from collections import Counter
from pathlib import Path
import json,hashlib,argparse,struct,math
import numpy as np
import span_probe as p

LOCK='fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba'
FREEZE='3c40e6d4ed1a2b565f81e28b617675e5b4d5783eb117bc6f632cc241b146ccfc'

def sha(v,kind='<i4'):return hashlib.sha256(np.asarray(v,dtype=kind).tobytes()).hexdigest()

def run(cache,run):
    s=p.read(p.pin(run/'protocol.json',LOCK));z=p.read(p.pin(run/'freeze.json',FREEZE));p.pin(Path(p.__file__),s['dependency']);roots,ry,folds,words,labels=p.load(cache);n=len(roots);rows=roots+words;y=ry.tolist()+labels;seen=set();cnt=0;maxgap=0.
    # Each positive ID belongs to a disjoint unigram or adjacent pair bucket.
    def tokens(w):return set(w)|{(a+1)*30522+b for a,b in zip(w[:-1],w[1:])}
    for j,md in enumerate(s['folds']):
        ix=[i for i,f in enumerate(folds) if f==j];queries=[roots[i] for i in ix];exp,hits=p.trie_check(queries,words);remove,_=p.independent_choice(words,labels,exp)
        for policy,drop in [('matched_block',remove),('purged',exp)]:
            fit=[i for i,k in enumerate(folds) if k!=j]+[n+i for i in range(len(words)) if i not in drop];key=sha(fit);p.check(key==md['methods'][policy]['fit_hash'] and set(fit).isdisjoint(ix),'membership')
            if key in seen:continue
            seen.add(key);counts=[Counter(),Counter()]
            for i in fit:counts[y[i]].update(tokens(rows[i]))
            vocab=sorted(set(counts[0])|set(counts[1]));dictionary=set(vocab);p.check(all((104<=i<30522) or (104<=divmod(i,30522)[0]-1<30522 and 104<=i%30522<30522) for i in dictionary),'feature-code domain')
            unknown=sum(len(tokens(w)-dictionary) for w in queries);empty=sum(not (tokens(w)&dictionary) for w in queries);arr=[np.array([1+c[i] for i in vocab],dtype='f8') for c in counts]
            weights=np.log(arr[1]/sum(arr[1]))-np.log(arr[0]/sum(arr[0]))
            for view,w in [('ratio',weights),('plain',np.ones(len(vocab)))]:
                r=z['fits'][key][view];d=run/'fits'/key/view;p.check(p.read(d/'record.json')==r and r['query_hash']==sha(ix),'row identities');p.check(r['vocab']==sha(vocab) and r['width']==len(vocab) and r['scale']==sha(w,'<f8') and r['unknown_features']==unknown and r['empty_queries']==empty,'class count and fold vocabulary')
                first,other=[np.load(p.pin(d/(k+'.npy'),r[k]),allow_pickle=False) for k in ('score','check')];gap=float(np.max(abs(first-other)));maxgap=max(maxgap,gap);p.check(np.array_equal(first>0,other>0) and gap==r['numerics']['max_margin_gap'] and float(np.min(abs(first)))==r['numerics']['min_abs_margin'],'private margins');cnt+=len(first)
    p.check(len(seen)==9 and cnt==21838 and maxgap<1e-4,'audit size');return dict(protocol=LOCK,freeze=FREEZE,rosters=len(seen),score_pairs=cnt,scale_commitments=2*len(seen),max_abs_gap=maxgap,source=p.h(Path(__file__)))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ['cache','run','out']:a.add_argument('--'+k,type=Path,required=True)
    b=a.parse_args();r=run(b.cache,b.run)
    with b.out.open('x') as f:json.dump(r,f,indent=2,sort_keys=True);f.write('\n')
    print(r)

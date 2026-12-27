"""Two feature maps; no model weights or evaluation split dependencies. Requires pinned PR53 directory on PYTHONPATH."""
import argparse,json,hashlib,math,time,resource
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import sparse
import scipy
import span_probe as p
from sharing import PLAN,PRIOR,CODE,VOCAB,NAMES,need,gate,mapping
HERE=Path(__file__).resolve().parent

def check_map(words,bags,perm,groups,single):
    by_key=defaultdict(list);need(len(words)==len(bags)==len(perm) and sorted(perm)==list(range(len(words))),'permutation')
    for i,w in enumerate(words):
        is_cont=w.startswith('##');text=w[2:] if is_cont else w;allowed=i>=104 and len(text)>=3 and all('a'<=c<='z' for c in text)
        if not allowed:need(perm[i]==i and not bags[i],'ineligible');continue
        s='<'+text+'>';expected={a+b+c for a,b,c in zip(s,s[1:],s[2:])};need(set(bags[i])==expected and len(bags[i])==len(expected),'dictionary')
        key=hashlib.sha256(b'spelling-screen-v1:'+i.to_bytes(4,'little',signed=True)).hexdigest();by_key[(is_cont,len(text),len(expected))].append((key,i))
    need(len(by_key)==groups and sum(len(z)==1 for z in by_key.values())==single,'strata')
    for group in by_key.values():
        a=[i for _,i in sorted(group)];off=len(a)//2;need([perm[i] for i in a]==a[off:]+a[:off],'rotation')

def features(vocab,bags,perm):
    n=len(vocab);lex={z:i+n for i,z in enumerate(sorted({g for row in bags for g in row}))};shape=n,n+len(lex);cols=[];values=[];ptr=[0]
    for i,k in enumerate(perm):
        seq=bags[k];cols.append(i);values.append(2**-.5 if seq else 1.)
        if seq:
            cols.extend(lex[g] for g in seq);values.extend([1./math.sqrt(2*len(seq))]*len(seq))
        ptr.append(len(values))
    m=sparse.csr_matrix((values,cols,ptr),shape=shape);need(m.has_canonical_format and np.max(abs(m.power(2).sum(axis=1).A1-1.))<1e-12,'unit norm')
    for i,k in enumerate(perm):
        lo,hi=m.indptr[i:i+2];ix=m.indices[lo:hi];v=m.data[lo:hi];need(ix[0]==i and set(ix[1:])=={lex[x] for x in bags[k]} and np.all(v>0),'identity or gram')
        if hi-lo>1:need(abs(v[0]**2-.5)<1e-13 and min(v[1:])==max(v[1:]),'energy')
    return m

def info(scores,y):
    n=len(y);need(n and set(y.tolist())<={0,1} and set(scores)==set(NAMES),'score inventory');res={'n':n};hits={}
    for key,v in scores.items():
        need(v.shape==y.shape and np.isfinite(v).all(),'predictions');a=hits[key]=((v>0)==y);sse=float(np.dot(v-(2*y-1),v-(2*y-1)));res[key]=dict(correct=int(a.sum()),mse=sse/n,sse=sse)
    res['paired']=p.compare(scores['real'],scores['rotated'],y);need(res['paired']['fixed']-res['paired']['lost']==res['real']['correct']-res['rotated']['correct'],'paired')
    return res

def membership(roots,folds,words,j,prior):
    hold=np.flatnonzero(folds==j);fit=np.flatnonzero(folds!=j);q=[roots[i] for i in hold];exp,hits=p.exposed(q,words);need((exp,hits)==p.trie_check(q,words),'exposure')
    ix=np.r_[fit,np.fromiter((len(roots)+i for i in range(len(words)) if i not in exp),dtype='i8')];tag=hashlib.sha256(p.code(ix)).hexdigest();old=prior['methods']['purged']
    need(tag==old['fit_hash'] and len(ix)==old['n_fit']==len(set(ix)) and set(ix).isdisjoint(hold) and len(exp)==prior['n_exposed'] and len(hold)==prior['n_query'] and prior['fold']==j,'full purging')
    need(all(i-len(roots) not in exp for i in ix if i>=len(roots)),'residual exact exposure')
    return ix,hold,dict(fold=j,fit_hash=tag,n_fit=len(ix),removed=len(exp))

def run(cache,vocab):
    tic=time.monotonic();start=time.process_time();p.pin(HERE/'DESIGN.md',PLAN);p.pin(Path(p.__file__),CODE);ref=p.read(p.pin(HERE/'prior.json',PRIOR));w=p.pin(vocab,VOCAB).read_text().splitlines();need(len(w)==len(set(w))==30522,'lexicon')
    bags,perm,groups,single=mapping(w);check_map(w,bags,perm,groups,single);eligible=np.array([bool(b) for b in bags]);need(np.count_nonzero(eligible)==sum(int(i!=k) for i,k in enumerate(perm))+single,'permutation coverage')
    roots,ry,folds,words,labels=p.load(cache);n=len(roots);x=p.counts(roots+words);y=np.r_[ry,labels];need(x.has_canonical_format and ref['manifest']==p.MANIFEST and n==6047,'counts')
    plans=[membership(roots,folds,words,j,ref['folds'][j]) for j in range(5)];need(sorted(i for _,hold,_ in plans for i in hold)==list(range(n)),'cross fit')
    slices=np.zeros(n,dtype=bool);seen=np.zeros(n,dtype=bool);fold_results=[]
    for ix,hold,v in plans:
        covered=np.bincount(x[ix].indices,minlength=len(w))>0;unset=(~covered)&eligible;slices[hold]=np.asarray((x[hold]@unset.astype(float))>0);seen[hold]=True
        need(slices[hold].tolist()==[any(eligible[t] and not covered[t] for t in roots[i]) for i in hold],'coverage slice')
    need(seen.all(),'coverage');raw={};diagnostics=[];cols=None
    for name,indices in zip(NAMES,(range(len(w)),perm)):
        m=features(w,bags,indices);z=(x@m).tocsr();z.sum_duplicates();z.sort_indices();need(z.has_canonical_format and np.isfinite(z.data).all(),'feature layout')
        if cols is None:cols=z.shape[1]
        need(cols==z.shape[1] and np.allclose(z[:,:len(w)].multiply(z[:,:len(w)]).sum(axis=1).A1,x.power(2)@np.where(eligible,.5,1.)),'ID energy')
        score=raw[name]=np.full(n,np.nan)
        for ix,hold,v in plans:
            need(np.isnan(score[hold]).all(),'repeated fold');values,diag=p.predict(z[ix],y[ix],z[hold]);score[hold]=values;diagnostics.append(dict(method=name,fold=v['fold'],**diag))
            print('solvers checked',name,v['fold'],len(hold),'queries',flush=True)
        del z,m
    for ix,hold,v in plans:fold_results.append(dict(**v,**info({k:q[hold] for k,q in raw.items()},ry[hold])))
    summary=info(raw,ry);decision=gate(summary,ref['summary']['purged'],fold_results);slices_out=None
    if min(sum(slices),sum(~slices))>=30:slices_out={name:info({k:q[mask] for k,q in raw.items()},ry[mask]) for name,mask in [('missing',slices),('covered',~slices)]}
    return dict(design=PLAN,vocab=VOCAB,prior=PRIOR,dependency=CODE,files={k:p.h(HERE/k) for k in ('screen.py','sharing.py')},mapping=dict(eligible=int(sum(eligible)),fixed_singletons=single,groups=groups,trigrams=cols-len(w),rotation_digest=hashlib.sha256(p.code(perm)).hexdigest()),
            folds=fold_results,summary=summary,slices=slices_out,checks=diagnostics,gate=decision,consider_transformer=all(decision.values()),
            scope='Training-only sparse linear screen. Pretrained WordPiece vocabulary only. No Transformer or held-out results.',runtime=dict(numpy=np.__version__,scipy=scipy.__version__,seconds=time.monotonic()-tic,cpu_s=time.process_time()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ['cache','vocab','out']:a.add_argument('--'+k,type=Path,required=True)
    args=a.parse_args();need(not args.out.exists(),'existing run');v=run(args.cache,args.vocab)
    with args.out.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(p.h(args.out),v['summary'],v['gate'],v['runtime'])

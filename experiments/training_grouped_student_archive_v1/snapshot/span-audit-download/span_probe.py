"""Train-only fold simulation on the original frozen clean roster."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,struct,time,json,math,argparse,resource
import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import lsqr,cg,LinearOperator

HERE=Path(__file__).resolve().parent
LOCK='125467400aea24815795fd4710da4ef026afce09897647f98591b24a6a8f58ce'
PRIOR='2c9992278ecf50838f034327806b11e006e2584587e811677f92b6c265f3d584'
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
NAMES=('all','matched_block','placebo','purged');CONTRASTS=(('placebo','matched_block'),('all','purged'))

def check(c,w):
    if not c:raise ValueError(w)

def h(f):
    check(f.is_file() and f.absolute()==f.resolve(),'file path');s=hashlib.sha256()
    with f.open('rb') as z:
        for b in iter(lambda:z.read(131072),b''):s.update(b)
    return s.hexdigest()

def pin(f,key):check(h(f)==key,'digest: '+f.name);return f

def read(f):return json.loads(f.read_bytes())
def code(x):return np.asarray(x,dtype='<i4').tobytes()
def fold(x):return int.from_bytes(hashlib.sha256(b'lexical-readout-v1:'+code(sorted(x))).digest()[:8],'big')%5

def unique(rows):
    q={}
    for w,y in rows:
        check(y in (0,1) and len(w)>0,'non-root');check(q.setdefault(w,y)==y,'conflict')
    return q

def load(cache):
    pin(HERE/'DESIGN.md',LOCK);prev=read(pin(HERE/'prior-readout.json',PRIOR));m=read(pin(cache/'manifest.json',MANIFEST));d=cache/'base';info=read(pin(d/'record.json',m['base']))['arrays']
    def get(k):return np.load(pin(d/(k+'.npy'),info[k]),allow_pickle=False,mmap_mode='r')
    ix=get('root_ix').tolist();x=get('tokens')[:66215];y=get('gold').tolist();lens=get('lengths')[:66215];keep=set(ix)
    check(len(keep)==len(ix)==6047 and max(ix)<len(x)==len(y)==66215 and min(ix)>=0 and set(y)=={0,1},'inventory')
    check(np.all(x[:,0]==101) and np.all(x[np.arange(len(x)),lens-1]==102) and np.all(x[np.arange(64)>=lens[:,None]]==0),'padding')
    v=[tuple(row[1:int(n)-1].tolist()) for row,n in zip(x,lens)];check(all(0<len(z)<=62 and min(z)>=104 and max(z)<30522 for z in v),'content')
    roots=[v[i] for i in ix];f=np.array([fold(k) for k in roots]);check(hashlib.sha256(f.astype('u1').tobytes()).hexdigest()==prev['fold_order_hash'] and len(set(roots))==prev['groups']==6047,'fold identity')
    phrases=unique((w,y[i]) for i,w in enumerate(v) if i not in keep);check(not set(roots).intersection(phrases),'root duplicate')
    return roots,np.array([y[i] for i in ix],dtype='i8'),f,list(phrases),list(phrases.values())

def exposed(queries,words):
    index={w:i for i,w in enumerate(words) if len(w)>=4};found=set();by_root=[]
    for x in queries:
        hits={index[x[i:j]] for i in range(len(x)-3) for j in range(i+4,len(x)+1) if x[i:j] in index};by_root.append(bool(hits));found.update(hits)
    return found,sum(by_root)

def trie_check(queries,words):
    trie={}
    for i,w in enumerate(words):
        if len(w)>=4:
            sub=trie
            for t in w:sub=sub.setdefault(t,{})
            sub[None]=i
    result=set();count=0
    for x in queries:
        any_hit=False
        for i in range(len(x)):
            p=trie
            for v in x[i:]:
                if v not in p:break
                p=p[v]
                if None in p:result.add(p[None]);any_hit=True
        count+=int(any_hit)
    return result,count

def choose(words,labels,exp):
    buckets=defaultdict(lambda:[[],[]]);a=set();b=set()
    for j,w in enumerate(words):
        if len(w)<4:continue
        key=(len(w),labels[j]);rank=hashlib.sha256(b'span-control-v1:'+code(w)).digest();buckets[key][int(j in exp)].append((rank,j))
    for z,t in buckets.values():
        n=min(len(z),len(t));a.update(i for _,i in sorted(t)[:n]);b.update(i for _,i in sorted(z)[:n])
    hist=lambda rows:Counter((len(words[i]),labels[i]) for i in rows)
    check(a<=exp and not b.intersection(exp) and hist(a)==hist(b),'control matching')
    return {'all':set(),'matched_block':a,'placebo':b,'purged':exp}

def independent_choice(words,labels,exp):
    key=lambda i:hashlib.sha256(b'span-control-v1:'+struct.pack('<'+'i'*len(words[i]),*words[i])).hexdigest()
    pool=defaultdict(list);witness=defaultdict(list)
    for i in sorted(range(len(words)),key=key):
        if len(words[i])<4:continue
        (witness if i in exp else pool)[len(words[i]),labels[i]].append(i)
    pairs=[(u,v) for k in witness for u,v in zip(witness[k],pool[k])];return {u for u,v in pairs},{v for u,v in pairs}

def counts(words):
    length=np.array(list(map(len,words)));check(min(length)>0,'empty content')
    x=sparse.csr_matrix((np.repeat(1./np.sqrt(length),length),np.fromiter((i for s in words for i in s),dtype='i4'),np.r_[0,np.cumsum(length)]),shape=(len(words),30522))
    # Duplicate entries represent repeated words, not distinct coordinates.
    x.sum_duplicates();check(x.has_canonical_format,'uncoalesced counts');return x

def predict(x,y,z):
    check(x.has_canonical_format and z.has_canonical_format,'uncoalesced counts');check(set(y)=={0,1} and x.shape[0]==len(y),'label inventory');target=y.astype(float)*2-1;mean=target.mean();yc=target-mean
    center=x.mean(axis=0).A1;reg=float(x.multiply(x).sum()-len(y)*(center@center))/1024;check(reg>0,'constant')
    op=LinearOperator(x.shape,matvec=lambda v:x@v-center@v,rmatvec=lambda v:x.T@v-center*v.sum(),dtype='f8')
    ans=lsqr(op,yc,atol=1e-12,btol=1e-12,damp=math.sqrt(reg),iter_lim=1000);check(ans[1] in (1,2),'LSQR')
    w=ans[0];pred=z@w+(mean-center@w)
    # Independently solve the intercept-inclusive block normal equations. The intercept is unpenalized.
    sums=x.sum(axis=0).A1;lam=float((np.dot(x.data,x.data)-sums@sums/len(y))/1024);check(abs(lam-reg)<1e-9,'penalty')
    def mv(b):
        a=x@b[:-1]+b[-1];return np.r_[x.T@a+lam*b[:-1],a.sum()]
    n=x.shape[1]+1;matrix=LinearOperator((n,n),matvec=mv,dtype='f8');rhs=np.r_[x.T@target,target.sum()]
    sol,info=cg(matrix,rhs,rtol=1e-12,atol=1e-12,maxiter=1000);check(info==0,'CG');other=z@sol[:-1]+sol[-1];gap=float(np.max(abs(other-pred)))
    check(gap<1e-7 and np.array_equal(pred>0,other>0) and np.isfinite(pred).all(),'solver match')
    return pred,dict(penalty=reg,max_score_error=gap,iterations=int(ans[2]))

def compare(a,b,y):
    first=(a>0)==y;second=(b>0)==y
    return dict(fixed=int((first&~second).sum()),lost=int((~first&second).sum()))

def run(cache):
    tic=time.monotonic();cpu=time.process_time();roots,ry,folds,words,labels=load(cache);n=len(roots);source=counts(roots+words);target=np.r_[ry,labels];out=[];scores={k:np.full(n,np.nan) for k in NAMES};solver_count=0
    for j in range(5):
        hold=np.flatnonzero(folds==j);kept=np.flatnonzero(folds!=j);queries=[roots[i] for i in hold];exp,nq=exposed(queries,words);a,b=trie_check(queries,words);check(exp==a and nq==b,'exposure check')
        drop=choose(words,labels,exp);check(independent_choice(words,labels,exp)==(drop['matched_block'],drop['placebo']),'independent match')
        res={};unique_fits={};query_y=ry[hold]
        for name in NAMES:
            removed=drop[name];ix=np.r_[kept,np.fromiter((n+t for t in range(len(words)) if t not in removed),dtype='i8')];check(len(ix)==len(set(ix)) and not set(hold).intersection(ix),'fold isolation')
            tag=hashlib.sha256(code(ix)).hexdigest();check(np.isnan(scores[name][hold]).all(),'repeat')
            if tag not in unique_fits:unique_fits[tag]=predict(source[ix],target[ix],source[hold]);solver_count+=1
            v,diag=unique_fits[tag];scores[name][hold]=v;res[name]=dict(n_fit=len(ix),dropped=len(removed),fit_hash=tag,correct=int(((v>0)==query_y).sum()),sse=float(np.sum((v-(2*query_y-1))**2)),**diag)
        data=dict(fold=j,n_query=len(hold),roots_with_span=nq,n_exposed=len(exp),n_matched=len(drop['matched_block']),methods=res,paired={a+'_minus_'+b:compare(scores[a][hold],scores[b][hold],query_y) for a,b in CONTRASTS});out.append(data)
        print('fold',j,len(queries),nq,len(exp),data['n_matched'],[res[k]['correct'] for k in NAMES],flush=True)
    check(all(np.isfinite(s).all() for s in scores.values()),'fold coverage')
    summary={k:dict(correct=int(((s>0)==ry).sum()),agreement=float(((s>0)==ry).mean()),mse=float(np.mean((s-(2*ry-1))**2))) for k,s in scores.items()};paired={}
    for a,b in CONTRASTS:
        c=compare(scores[a],scores[b],ry);paired[a+'_minus_'+b]=dict(**c,difference=(c['fixed']-c['lost'])/n)
    return dict(design=LOCK,prior=PRIOR,manifest=MANIFEST,source=h(Path(__file__)),n=n,unique_nonroot=len(words),nonroot_rows=66215-n,folds=out,summary=summary,paired=paired,
        primary='placebo_minus_matched_block',solver_count=solver_count,coverage=sum(z['roots_with_span'] for z in out),max_abs_error=max(q['max_score_error'] for w in out for q in w['methods'].values()),
        scope='Training-fold concordance only. No original dev, historical internal split, test or teacher model reads.',runtime=dict(seconds=time.monotonic()-tic,process_cpu_s=time.process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,numpy=np.__version__,scipy=scipy.__version__))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();check(not a.out.exists(),'prior measurement');r=run(a.cache)
    with a.out.open('x') as f:json.dump(r,f,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True);f.write('\n')
    print(h(a.out),r['summary'],r['paired'],r['runtime'],r['max_abs_error'])

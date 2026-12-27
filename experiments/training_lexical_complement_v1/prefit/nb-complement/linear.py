"""Feature construction and two convex solvers. No evaluation-data imports."""
from collections import Counter
import math,hashlib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg,LinearOperator
from scipy.special import expit
from scipy.optimize import minimize

ALPHA=.25;BASE=30522;METHODS=('ratio','plain')

def need(b,s):
    if not b:raise ValueError(s)

def bytes_hash(x,dt='<i4'):
    z=np.ascontiguousarray(x,dtype=dt);return hashlib.sha256(memoryview(z).cast('B')).hexdigest()

def ids(w):
    need(len(w)>0 and min(w)>=104 and max(w)<BASE,'content tokens')
    return sorted(set(w).union(BASE*(int(x)+1)+int(y) for x,y in zip(w,w[1:])))

def raw(rows):
    indices=[];ptr=[0]
    for w in rows:
        indices.extend(ids(w));ptr.append(len(indices))
    return np.asarray(indices,dtype='i4'),np.asarray(ptr,dtype='i4')

def build(keys,ptr,ix,vocab=None):
    # No columns from the omitted roots enter a fit vocabulary.
    need(len(ix) and len(set(ix))==len(ix) and min(ix)>=0 and max(ix)<len(ptr)-1,'row indices');q=np.concatenate([keys[ptr[i]:ptr[i+1]] for i in ix]);lengths=ptr[ix+1]-ptr[ix];offsets=np.r_[0,np.cumsum(lengths)]
    if vocab is None:vocab=np.unique(q)
    need(len(vocab)>0 and (np.diff(vocab)>0).all(),'dictionary');matches=np.searchsorted(vocab,q);known=(matches<len(vocab))&(vocab[np.minimum(matches,len(vocab)-1)]==q)
    compact=np.r_[0,np.cumsum(known)][offsets];m=sparse.csr_matrix((np.ones(int(known.sum())),matches[known],compact),shape=(len(ix),len(vocab)));need(m.has_canonical_format and m.nnz==known.sum(),'binary entries')
    return vocab,m,int((~known).sum())

def maps(x,z,y,view):
    need(view in METHODS and y.shape==(x.shape[0],) and set(y)=={0,1} and x.shape[1]==z.shape[1],'feature dimensions');width=x.shape[1];need(x.has_canonical_format and np.all(x.data==1),'presence features')
    if view=='plain':scale=np.ones(width)
    else:
        plus=1+x.T@y;minus=1+x.T@(1-y);scale=np.log(plus/plus.sum())-np.log(minus/minus.sum())
        # Independent class frequencies via sparse row selection / bincount.
        a=1+np.bincount(x[y==1].indices,minlength=width);b=1+np.bincount(x[y==0].indices,minlength=width);other=np.log((a/b)*(float(b.sum())/float(a.sum())))
        need(np.max(np.abs(scale-other))<1e-12 and np.isfinite(scale).all(),'count ratios')
    def norm(m):
        r=m.copy();r.data*=scale[r.indices];r.eliminate_zeros();s=np.sqrt(r.power(2).sum(axis=1).A1);r.data/=np.repeat(np.where(s>0,s,1.),np.diff(r.indptr));r=sparse.hstack((r,np.ones((len(s),1))),format='csr');r.sort_indices()
        need(r.has_canonical_format and np.max(np.abs(r.power(2).sum(axis=1).A1-(1+(s>0).astype(float))))<1e-11,'row norm');return r
    return norm(x),norm(z),bytes_hash(scale,'<f8')

def newton(x,y):
    # Jacobi-preconditioned matrix-free Newton steps with backtracking. No query inputs.
    w=np.zeros(x.shape[1]);squares=x.power(2);revs=x.T;rounds=0
    for it in range(40):
        t=x@w;v=expit(t);g=revs@(v-y)+ALPHA*w;gn=float(np.linalg.norm(g));obj=float(np.logaddexp(0.,t).sum()-y@t+.5*ALPHA*(w@w))
        if gn<2e-9:return w,dict(gradient=gn,iterations=it,cg_steps=rounds,objective=obj)
        d=v*(1-v);diag=squares.T@d+ALPHA;hw=LinearOperator((len(w),len(w)),matvec=lambda r:revs@(d*(x@r))+ALPHA*r,dtype='f8');pre=LinearOperator(hw.shape,matvec=lambda r:r/diag,dtype='f8')
        def tick(v):
            nonlocal rounds
            rounds+=1
        step,info=cg(hw,g,M=pre,rtol=min(.03,.01*gn),atol=1e-12,maxiter=600,callback=tick);need(info==0 and step@g>0,'Newton direction');a=1.;proj=x@step;dn=float(g@step)
        for _ in range(40):
            test=w-a*step;u=t-a*proj;cost=float(np.logaddexp(0.,u).sum()-y@u+.5*ALPHA*(test@test))
            if cost<=obj-.0001*a*dn+1e-9:break
            a*=.5
        else:raise ValueError('line search')
        w=test
    raise ValueError('Newton did not converge')

def quasi(x,y):
    # Independently signed loss; precondition by training-column norm only.
    d=(.25*x.power(2).sum(axis=0).A1+ALPHA)**-.5;sign=1.-2.*y.astype('f8')
    def objective(b):
        w=d*b;z=sign*(x@w);return float(np.logaddexp(0.,z).sum()+.5*ALPHA*np.dot(w,w)),d*(x.T@(sign*expit(z))+ALPHA*w)
    out=minimize(objective,np.zeros(len(d)),jac=True,method='L-BFGS-B',options=dict(maxcor=16,maxls=60,maxiter=2000,ftol=0.,gtol=1e-10));need(out.success and np.isfinite(out.fun),'quasi Newton');return d*out.x,dict(iterations=int(out.nit),objective=float(out.fun))

def fit(x,z,y):
    need(set(y)=={0,1} and x.shape[0]==len(y) and x.shape[1]==z.shape[1] and np.isfinite(x.data).all() and np.isfinite(z.data).all(),'training data')
    w,proof=newton(x,y);v,second=quasi(x,y);a=z@w;b=z@v;gap=float(np.max(abs(a-b)));radius=math.sqrt(2)*proof['gradient']/ALPHA;low=float(np.min(abs(a)))
    need(proof['gradient']<1e-7 and low>radius and np.isfinite(a).all() and np.isfinite(b).all(),'stationarity or unresolved margin');need(np.array_equal(a>0,b>0) and gap<1e-4,'solver signs or gap');need(abs(second['objective']-proof['objective'])<1e-6,'objective match')
    return a,b,dict(newton=proof,lbfgs=second,margin_bound=radius,min_abs_margin=low,max_margin_gap=gap,coefficient_commitment=bytes_hash(w,'<f8'))

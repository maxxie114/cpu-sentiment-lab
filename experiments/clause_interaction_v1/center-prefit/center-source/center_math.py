"""One fixed terminal-only transformation; no dataset or forward calls."""
import math
import numpy as np
import torch

TOKEN='tokens.weight'

def need(ok,msg):
    if not ok:raise ValueError(msg)

def construct(p,t,n):
    need(set(p)==set(t)==set(n) and TOKEN in p and len(p)>1,'tensor inventory')
    plus={};minus={}
    for k in sorted(p):
        a,b,c=p[k],t[k],n[k]
        need(all(x.device.type=='cpu' and x.dtype==torch.float32 and x.shape==a.shape and torch.isfinite(x).all() for x in (a,b,c)),'layout')
        if k==TOKEN:
            need(torch.equal(a,b) and torch.equal(a,c),'frozen token table');plus[k]=a;minus[k]=a;continue
        delta=(b.double()-c.double())/2
        plus[k]=(a.double()+delta).float();minus[k]=(a.double()-delta).float()
    return plus,minus

def independent(p,t,n,plus,minus,prior_squared):
    need(set(p)==set(t)==set(n)==set(plus)==set(minus) and TOKEN in p and prior_squared>0,'inventory or energy')
    maximum=[0.]*3;ss=[0.]*3;count=0
    for k in p:
        if k==TOKEN:
            need(all(torch.equal(p[k],v[k]) for v in (t,n,plus,minus)),'token drift');continue
        need(all(z[k].shape==p[k].shape and z[k].dtype==torch.float32 for z in (p,t,n,plus,minus)),'shape')
        a,b,c,l,r=[v[k].detach().numpy().astype('f8') for v in (p,t,n,plus,minus)];need(all(np.isfinite(x).all() for x in (a,b,c,l,r)),'nonfinite')
        mid=(b+c)*.5;shared=mid-a;count+=a.size
        for i,err in enumerate((max(np.max(abs((b-shared)-l)),np.max(abs((c-shared)-r))),np.max(abs((l+r)*.5-a)),np.max(abs((l-r)-(b-c))))):maximum[i]=max(maximum[i],float(err))
        for i,z in enumerate((l-a,r-a,b-c)):ss[i]+=float(np.sum(z*z))
    need(count>0 and max(maximum)<=1e-6,'reconstruction')
    need(all(math.isclose(v,prior_squared,rel_tol=1e-5,abs_tol=0.) and v>0 for v in [4*ss[0],4*ss[1],ss[2]]),'norms')
    return dict(coordinates=count,token_coordinates=p[TOKEN].numel(),route_max_error=maximum[0],midpoint_max_error=maximum[1],contrast_max_error=maximum[2],
                plus_squared=ss[0],minus_squared=ss[1],original_difference_squared=ss[2],prior_squared=prior_squared)

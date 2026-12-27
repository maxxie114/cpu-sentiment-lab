"""Signed responses for a four-input matched design. No target labels."""
import statistics, math
import numpy as np

def check(b,m):
    if not b:raise ValueError(m)

def vector(x):
    check(x.dtype==np.float32 and x.ndim==3 and x.shape[1:]==(4,2) and len(x)>0 and np.isfinite(x).all(),'response layout')
    a=x.astype('f8');m=a[:,:,1]-a[:,:,0];s=np.tanh(m/5);b=(s[:,0]-s[:,1])/2;z=(s[:,2]-s[:,3])/2;i=(b-z)/2;positive=m>0
    table={tag:dict(mean=float(v.mean()),median=float(np.median(v)),positive=int((v>0).sum()),zero=int((v==0).sum()),negative=int((v<0).sum()),sd=float(np.std(v,ddof=0))) for tag,v in [('but',b),('although',z),('interaction',i)]}
    table.update(both_expected=int(((b>0)&(z<0)).sum()),but_reversals=int((positive[:,0]!=positive[:,1]).sum()),although_reversals=int((positive[:,2]!=positive[:,3]).sum()))
    return table,i

def decision(t,n,diff):
    i=t['interaction'];tests=dict(teacher_mean=i['mean']>=.10,teacher_positive=10*i['positive']>=7*n,headroom=diff>=.05)
    return dict(criteria=tests,eligible=all(tests.values()))

def results(teacher,student):
    check(teacher.shape==student.shape,'different inputs');t,u=vector(teacher);s,v=vector(student);d=u-v
    return dict(n=len(u),teacher=t,student=s,contrast=dict(mean=float(d.mean()),median=float(np.median(d)),teacher_greater=int((d>0).sum()),
      same_strict_sign=int(((u*v)>0).sum()),mean_abs_difference=float(np.abs(d).mean())),**decision(t,len(u),float(d.mean())))

def scalar(raw):
    # Separate reduction: subtract logistic probabilities rather than tanh-transformed margins.
    def logistic(z):
        if z<0:return math.exp(z)/(1+math.exp(z))
        return 1/(1+math.exp(-z))
    n=len(raw);but=[];alth=[];i=[];fb=fa=0
    for points in raw.tolist():
        m=[(b-a)/2.5 for a,b in points];p,q,r,s=[logistic(y) for y in m];b=p-q;c=r-s;but.append(b);alth.append(c);i.append((p+s-q-r)/2)
        fb+=int((m[0]>0)!=(m[1]>0));fa+=int((m[2]>0)!=(m[3]>0))
    out={}
    for k,l in [('but',but),('although',alth),('interaction',i)]:
        out[k]=dict(mean=math.fsum(l)/n,median=statistics.median(l),positive=sum(x>0 for x in l),zero=sum(x==0 for x in l),negative=sum(x<0 for x in l),sd=statistics.pstdev(l))
    return dict(**out,both_expected=sum(x>0 and y<0 for x,y in zip(but,alth)),but_reversals=fb,although_reversals=fa),i

def audit(x,y,report):
    first,a=scalar(x);second,b=scalar(y);n=len(a);check(len(b)==n==report['n'],'count');d=[u-v for u,v in zip(a,b)]
    comp=dict(mean=statistics.mean(d),median=statistics.median(d),teacher_greater=sum(t>0 for t in d),same_strict_sign=sum(u*v>0 for u,v in zip(a,b)),mean_abs_difference=statistics.mean(map(abs,d)))
    checks=dict(teacher_mean=first['interaction']['mean']>=.1,teacher_positive=first['interaction']['positive']/n>=.7,headroom=comp['mean']>=.05)
    expected=dict(n=n,teacher=first,student=second,contrast=comp,eligible=all(checks.values()),criteria=checks);errors=[]
    def compare(want,actual):
        check(type(want)==type(actual),'type')
        if isinstance(want,dict):
            check(set(want)==set(actual),'keys')
            for k in want:compare(want[k],actual[k])
        elif isinstance(want,float):
            errors.append(abs(want-actual));check(math.isclose(want,actual,rel_tol=0.,abs_tol=1e-12),'float')
        else:check(want==actual,'counts or gate')
    compare(expected,report)
    return dict(scalar_response_pairs=n,logit_vectors=8*n,largest_abs_summary_error=max(errors),counts_match=True,gate=expected['eligible'])

"""Independent numerical check of grouped tails via conditioning on shared-error groups."""
import argparse,json,math,hashlib
from pathlib import Path
from plan import need,sha,DISPLAY,HERE,build
PIN='07f94d472c2528e1d17cfdd918a365eecb22f866a235c38dcad0bac83a8f12ca'

def grouped_tail(n,m,rho,p,k):
    import numpy as np
    from scipy.stats import binom
    # K groups share one result internally. B of those K succeed; other items are independent.
    if not rho or m==1:return float(binom.sf(k-1,n,p))
    if rho==1:return float(binom.sf(math.ceil(k/m)-1,n//m,p))
    groups=n//m;K,B=np.tril_indices(groups+1);num=n-m*K
    joint=binom.pmf(K,groups,rho)*binom.pmf(B,K,p);return float(joint@binom.sf(k-m*B-1,num,p))

def check(q):
    import scipy
    from scipy.stats import beta,binom
    need([r['n'] for r in q['grid']]==list(range(50,3001,50)),'grid');errors=[];bcount=0
    for r in q['grid']:
        n=r['n'];u=r['point_count'];v=r['critical'];need(u==math.ceil(9*n/10) and binom.sf(v-1,n,.9)<=.05<binom.sf(v-2,n,.9),'integer tail')
        need(set(r['probability'])=={'84','90','92','93','95'},'rates')
        for k,t in r['probability'].items():
            for method,cut in [('point',u),('stronger',v)]:
                x=binom.sf(cut-1,n,int(k)/100);need(math.isclose(t[method],x,rel_tol=1e-9,abs_tol=1e-180),'tail');errors.append(abs(t[method]-x))
        if n in DISPLAY:
            for k,name in [(u,'lower_at_point'),(v,'lower_at_critical')]:
                value=beta.ppf(.05,k,n-k+1);errors.append(abs(r[name]-value));bcount+=1
    need(set(q['power80'])=={'92','93','95'},'alternatives')
    for k,d in q['power80'].items():
        good=[v['n'] for v in q['grid'] if binom.sf(v['critical']-1,v['n'],int(k)/100)>=.8];bad=[n for n in range(50,3001,50) if n not in good];n=min(good)
        need(d==dict(first_grid_n=n,last_below=max(bad),expected_screened_half=2*n,expected_screened_three_quarters=4*n/3),'power grid')
    need(len(q['groups'])==13 and {(r['m'],r['rho']) for r in q['groups']}=={(1,0.)}|{(m,rho) for m in [5,10,20] for rho in [0.,.1,.3,1.]},'scenarios')
    for r in q['groups']:
        n,m,rho,v=[r[k] for k in ('n','m','rho','critical')];u=r['iid_cutoff'];need(n==1000 and r['groups']*m==n and u==q['grid'][19]['critical'] and math.isclose(n/r['variance_equivalent_n'],1+(m-1)*rho),'design')
        step=m if rho==1. else 1;need(v%step==0 and grouped_tail(n,m,rho,.90,v)<=.05<grouped_tail(n,m,rho,.90,v-step),'attainable threshold')
        for key,rate,cut in [('naive_null',.90,u),('size',.90,v),('power92',.92,v)]:errors.append(abs(r[key]-grouped_tail(n,m,rho,rate,cut)))
    need(bcount==16 and len(errors)==655 and max(errors)<1.e-10,'numerical agreement')
    return dict(independent_sizes=60,grouped_scenarios=13,one_sided_bounds=bcount,comparisons=len(errors),max_abs_error=float(max(errors)),scipy=scipy.__version__,analysis=PIN,checker=sha(Path(__file__)))

def verify():
    path=HERE/'analysis.json';need(sha(path)==PIN,'analysis pin');q=json.loads(path.read_bytes());need(q['source']==sha(HERE/'plan.py') and q['design']==sha(HERE/'PLAN.md'),'methods');b=build()
    def compare(a,b):
        if type(b) is dict:need(set(a)==set(b),'keys');[compare(a[k],v) for k,v in b.items()]
        elif type(b) is list:need(len(a)==len(b),'size');[compare(u,v) for u,v in zip(a,b)]
        elif type(b) is float:need(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),'replay float')
        else:need(a==b,'replay')
    compare(q,b);return q
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scipy',action='store_true');p.add_argument('--record',type=Path);a=p.parse_args();q=verify();print('Recomputed all 60 grid sizes and 13 dependence sensitivity cases; no model data.')
    if a.scipy:
        proof=check(q);print(proof)
        if a.record:
            with a.record.open('x') as f:json.dump(proof,f,sort_keys=True,indent=2);f.write('\n')

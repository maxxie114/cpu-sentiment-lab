"""Data-free planning for a fixed model. Integer binomial tails and grouped sensitivity."""
import math,hashlib,json,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
P=(84,90,92,93,95);ALTERNATIVES=(92,93,95);DISPLAY=(50,100,250,500,1000,1500,2000,3000)

def need(v,s):
    if not v:raise ValueError(s)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def numerators(n,p,limit):
    need(type(n) is int and n>0 and type(p) is int and 0<p<100 and 0<=limit<=n,'parameters')
    # Numerators of Pr(errors ≤ k), common denominator 100**n.
    term=p**n;total=term;yield total
    for j in range(limit):
        term,rem=divmod(term*(n-j)*(100-p),p*(j+1));need(rem==0,'integer recurrence');total+=term;yield total

def critical(n):
    den=100**n;last=-1
    for j,v in enumerate(numerators(n,90,n)):
        if v*20>den:break
        last=j
    return n-last # n+1 means no rejection possible

def upper(n,k,p):
    need(type(n) is int and n>0 and 0<=k<=n+1 and 0<=p<=1,'range')
    if k>n or not p:return float(k==0)
    if p==1 or not k:return 1.
    return math.fsum(math.exp(math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)+(n-j)*math.log(p)+j*math.log1p(-p)) for j in range(n-k+1))

def lower(n,k):
    need(0<=k<=n and n>0,'bound');lo=0.;hi=1.
    if k==0:return 0.
    for _ in range(55):
        mid=(lo+hi)/2
        if upper(n,k,mid)<.05:lo=mid
        else:hi=mid
    return (lo+hi)/2

def row(n):
    need(n>=50 and n%50==0,'grid');point=9*n//10;crit=critical(n);den=100**n;cases={}
    for p in P:
        c=list(numerators(n,p,n-point));cases[str(p)]=dict(point=c[n-point]/den,stronger=c[n-crit]/den)
    result=dict(n=n,point_count=point,critical=crit,probability=cases)
    if n in DISPLAY:result.update(lower_at_point=lower(n,point),lower_at_critical=lower(n,crit))
    return result

def grouped(n,m,rho,p):
    need(type(m) is int and m>0 and n>0 and n%m==0 and 0<=rho<=1 and 0<p<1,'grouped')
    # Probability of exactly j errors within one group.
    group=[(1-rho)*math.comb(m,j)*p**(m-j)*(1-p)**j for j in range(m+1)]
    group[0]+=rho*p;group[-1]+=rho*(1-p);g=[(j,v) for j,v in enumerate(group) if v];mass=[1.]
    for _ in range(n//m):
        z=[0.]*(len(mass)+m)
        for j,v in g:
            for t,b in enumerate(mass):z[j+t]+=v*b
        mass=z
    need(abs(math.fsum(mass)-1)<1e-10,'group mass');return mass

def cluster_row(m,rho,n=1000):
    null=grouped(n,m,rho,.90);alt=grouped(n,m,rho,.92);iid=critical(n);stop=-1;cum=0.
    for j,t in enumerate(null):
        cum+=t
        if cum>.05:break
        if t>0:stop=j
    return dict(n=n,m=m,rho=rho,groups=n//m,variance_equivalent_n=n/(1+(m-1)*rho),iid_cutoff=iid,naive_null=math.fsum(null[:n-iid+1]),critical=n-stop,size=math.fsum(null[:stop+1]),power92=math.fsum(alt[:stop+1]))

def build():
    grid=[row(n) for n in range(50,3001,50)];decision={}
    for p in map(str,ALTERNATIVES):
        good=[x['n'] for x in grid if x['probability'][p]['stronger']>=.8];bad=[x['n'] for x in grid if x['n'] not in good];n=min(good)
        decision[p]=dict(first_grid_n=n,last_below=max(bad,default=None),expected_screened_half=2*n,expected_screened_three_quarters=4*n/3)
    cases=[cluster_row(1,0.)]+[cluster_row(m,r) for m in (5,10,20) for r in (0.,.1,.3,1.)]
    return dict(scope='Prospective arithmetic only. No model evaluation or human annotations. No change to the 90% release policy.',source=sha(HERE/'plan.py'),design=sha(HERE/'PLAN.md'),grid=grid,power80=decision,groups=cases)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);args=a.parse_args();need(not args.out.exists(),'output exists');z=build()
    with args.out.open('x') as f:json.dump(z,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print('aggregate',sha(args.out),'power',z['power80']);print('n, point, critical, bounds %, power at 92%')
    for r in z['grid']:
        if 'lower_at_point' in r:print(r['n'],r['point_count'],r['critical'],*[round(100*r[k],4) for k in ('lower_at_point','lower_at_critical')],round(100*r['probability']['92']['stronger'],4))
    print('sensitivity m,rho,cutoff,null at naive cutoff / corrected size / power under 92%')
    for c in z['groups']:print(c['m'],c['rho'],c['critical'],*[round(100*c[k],4) for k in ('naive_null','size','power92')])

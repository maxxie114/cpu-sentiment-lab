"""Path B. Cache audit using scalar decisions/loss, multiplicities, exact fractions, and disjoint prefix/suffix totals."""
from fractions import Fraction
from collections import Counter,defaultdict
import hashlib,math,struct
import numpy as np
from guard import check

POLICY=('aligned','rotated','uniform');STARTS=(601,607);PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'))

def parse(records,held,groups,models,marker):
    keys={f'{j}-{s}-{v}' for j in range(5) for s in STARTS for v in POLICY};check(set(models)==set(records)==keys and set(held)==set(range(5)),'audit coverage');rows={};by_block={};classes=defaultdict(list);owner={}
    for k in range(5):
        ix,_,y=held[k];check(len(ix)==len(y)>0 and all(type(t) is int and t in (0,1) for t in y),'audit labels');by_block[k]=list(ix)
        for q in ix:
            check(0<=q<len(groups) and q not in rows and owner.setdefault(groups[q],k)==k,'audit cluster');rows[q]={};classes[groups[q]].append(q)
        key=hashlib.sha256(struct.pack('<'+'i'*len(ix),*ix)).hexdigest()
        for s in STARTS:
            for m in POLICY:
                name=f'{k}-{s}-{m}';z=records[name];check(z['arm']==name and z['marker']==marker and z['model']==models[name] and z['indices']==key and z['n']==len(z['predictions'])==len(z['logits'])==len(ix),'audit binding')
                for q,v,target,pred in zip(ix,z['logits'],y,z['predictions']):
                    check(len(v)==2 and all(type(x) is float and math.isfinite(x) for x in v) and type(pred) is int and pred==int(v[1]>v[0]),'audit tie or logit');gap=v[1-target]-v[target];cost=max(gap,0.)+math.log1p(math.exp(-abs(gap)));rows[q][s,m]=(int(int(v[1]>v[0])==target),cost)
                check(sum(rows[q][s,m][0] for q in ix)==z['correct'] and abs(math.fsum(rows[q][s,m][1] for q in ix)/len(ix)-z['cross_entropy'])<1e-6,'audit per-arm totals')
    check(set(rows)==set(range(len(groups))) and set(classes)==set(range(len(classes))) and all(len(t)==6 for t in rows.values()),'audit exact inventory');return rows,by_block,classes

def panel(rows,keys):
    n=len(keys);methods={};comparisons={}
    for m in POLICY:
        data={str(s):dict(correct=sum(rows[i][s,m][0] for i in keys),ce=math.fsum(rows[i][s,m][1] for i in keys)/n) for s in STARTS};correct=sum(t['correct'] for t in data.values());methods[m]=dict(correct=correct,accuracy=correct/(2*n),ce=math.fsum(rows[i][s,m][1] for i in keys for s in STARTS)/(2*n),starts=data)
    for u,v in PAIRS:
        starts={}
        for s in STARTS:
            t=Counter((rows[i][s,u][0],rows[i][s,v][0]) for i in keys);x,y=t[1,0],t[0,1];starts[str(s)]=dict(fixed=x,lost=y,net=x-y)
        x=sum(z['fixed'] for z in starts.values());y=sum(z['lost'] for z in starts.values());net=methods[u]['correct']-methods[v]['correct'];check(net==x-y,'audit switches')
        comparisons[u+'_minus_'+v]=dict(fixed=x,lost=y,net=net,delta=net/(2*n),ce_change=methods[u]['ce']-methods[v]['ce'],starts=starts)
    return dict(roots=n,decisions_per_policy=2*n,methods=methods,contrasts=comparisons)

def group_rows(rows,classes):
    a=[]
    for j in range(len(classes)):
        ids=classes[j];totals={m:sum(rows[i][s,m][0] for i in ids for s in STARTS) for m in POLICY};a.append([len(ids)]+[totals[u]-totals[v] for u,v in PAIRS])
    return a

def exact_interval(nets,roots):
    check(len(nets)==len(roots)>0 and all(x>0 for x in roots),'sample roots');n=len(roots);values=sorted(Fraction(int(t),2*int(k)) for t,k in zip(nets,roots));return [float(values[(n*f+39)//40-1]) for f in (1,39)]

def grouped(a,draws,seed):
    n=len(a);sizes=[z[0] for z in a];big=sizes.index(max(sizes));check(n>1 and min(sizes)>0 and sizes.count(max(sizes))==1,'audit largest');matrix=np.asarray(a,dtype=np.int64);gen=np.random.Generator(np.random.PCG64(seed));out=[];h=hashlib.sha256()
    for j in range(0,draws,31):
        chunk=min(31,draws-j);ids=gen.integers(n,size=n*chunk,dtype=np.int64);w=np.bincount(ids+n*np.repeat(np.arange(chunk),n),minlength=n*chunk).reshape(chunk,n);check(np.all(w.sum(1)==n),'sample size');z=w@matrix
        h.update(z.astype('<i8',copy=False).tobytes());out.extend(z.tolist())
    den=[z[0] for z in out];intervals={};omissions={};prefix=[[0]*4];suffix=[[0]*4]
    for t in a:prefix.append([x+y for x,y in zip(t,prefix[-1])])
    for t in reversed(a):suffix.append([x+y for x,y in zip(t,suffix[-1])])
    leave=[[x+y for x,y in zip(prefix[i],suffix[n-i-1])] for i in range(n)]
    for j,(u,v) in enumerate(PAIRS,1):
        key=u+'_minus_'+v;intervals[key]=exact_interval([x[j] for x in out],den)
        if u=='aligned':
            vals=[Fraction(t[j],2*t[0]) for t in leave];omissions[key]=dict(minimum=float(min(vals)),maximum=float(max(vals)),positive=sum(x>0 for x in vals),zero=vals.count(0),negative=sum(x<0 for x in vals),without_largest_net=leave[big][j],without_largest_delta=float(vals[big]))
    return dict(groups=n,largest=max(sizes),without_largest_roots=leave[big][0],draws=draws,seed=seed,root_min=min(den),root_max=max(den),root_sum=sum(den),draw_digest=h.hexdigest(),intervals=intervals,omissions=omissions)

def gate(rows,by_block):
    def count(ix,m,seeds):return sum(rows[q][s,m][0] for q in ix for s in seeds)
    def cost(m):return math.fsum(rec[s,m][1] for rec in rows.values() for s in STARTS)
    out={}
    for m in ('rotated','uniform'):
        wins=sum(count(ix,'aligned',STARTS)>count(ix,m,STARTS) for ix in by_block.values());delta=count(rows,'aligned',STARTS)-count(rows,m,STARTS)
        out[m]=dict(both_starts=all(count(rows,'aligned',[s])>count(rows,m,[s]) for s in STARTS),one_point=delta>=(2*len(rows)+99)//100,no_worse_loss=cost('aligned')<=cost(m),four_blocks=wins>=4)
    return dict(controls=out,passed=all(x for v in out.values() for x in v.values()))

def evaluate(records,held,groups,models,marker,draws=20000,seed=20270115):
    rows,ix,classes=parse(records,held,groups,models,marker);a=group_rows(rows,classes)
    return dict(blocks={str(k):panel(rows,v) for k,v in ix.items()},pooled=panel(rows,range(len(rows))),decision=gate(rows,ix),component=grouped(a,draws,seed),decisions=6*len(rows),primary='aligned_minus_rotated')

def agree(x,y):
    check(type(x)==type(y),'audit type')
    if isinstance(x,dict):
        check(set(x)==set(y),'audit fields')
        for k in x:agree(x[k],y[k])
    elif isinstance(x,list):
        check(len(x)==len(y),'audit list')
        for t,s in zip(x,y):agree(t,s)
    elif type(x) is float:check(math.isfinite(x) and math.isfinite(y) and abs(x-y)<=1e-12,'audit floating-point discrepancy')
    else:check(x==y,'audit exact discrepancy')

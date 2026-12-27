"""Check what follows from the anonymous summary, without private predictions."""
import itertools,json,math,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
PIN='6777dc36bade5b5530e8c32c78bf2f628feecd582b9960be4ec97dc00256838b'
M=('replay','edit','anneal','aligned','capped','rotated','depth6','context','prime')
S=(503,509,521)
B=[f'{m}-l2sp-{s}' for s in (461,467) for m in ('old','broad')]
A=B+[i.replace('l2sp','sham') for i in B]+[i+'-'+v for i in B for v in ['leading','full']]
F=[str(i)+'-'+m for i in S for m in M]

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(b,m):
    if not b:raise ValueError(m)
def ints(v):return all(type(x) is int and x>=0 for x in v)

def verify(data):
    q=data['results'];n=q['n'];err=q['wrong'];g=q['grid'];check(n==872 and q['decisions']==43*n and set(err)==set(A+F) and ints(err.values()) and max(err.values())<=n,'inventory')
    check(data['original_test_opened'] is False and data['reused'] is True and data['checked_by_sets'] is True,'scope')
    check(len(g)==3 and all(len(row)==3 and ints(row) for row in g) and sum(map(sum,g))==n,'grid')
    for group,sizes in [(A,list(map(sum,g))),(F,list(map(sum,zip(*g))))]:
        right,mixed,wrong=sizes
        for k in group:check(wrong<=err[k]<=n-right,'marginal bounds')
        check(mixed<=sum(err[k]-wrong for k in group)<=mixed*(len(group)-1),'mixed bounds')
    p=q['persistent'];by=q['recipe_recovery'];check(p==119 and sum(g[2])<=p and set(by)==set(M),'persistent reference')
    for key,v in by.items():check(len(v)==4 and ints(v) and sum(v)==p,'recovery histogram')
    check(g[2][2]<=q['persistent_none_fresh']<=min(v[0] for v in by.values()) and max(v[3] for v in by.values())<=q['persistent_any_unanimous']<=min(p-q['persistent_none_fresh'],sum(v[3] for v in by.values())),'recovery bounds')
    tri=q['l2sp_triples'];check(len(tri)==4,'sizes')
    for group,v in [*zip(itertools.combinations(B,3),tri),([str(s)+'-replay' for s in S],q['replay_triple'])]:
        check(len(v)==4 and ints(v) and sum(v)==n and sum(i*c for i,c in enumerate(v))==sum(err[k] for k in group),'matched trios')
    cross=list(itertools.product(A,F));within=list(itertools.combinations(A,2));same=[];other=[]
    for x,y in itertools.combinations(F,2):(same if x[:3]==y[:3] else other).append((x,y))
    gs=dict(within_related=within,cross_lineage=cross,within_seed=same,between_seeds=other)
    check(set(gs)==set(q['pairs']) and sum(len(v) for v in gs.values())==math.comb(43,2),'pair inventory')
    for name,group in gs.items():
        a=q['pairs'][name];k=len(group);common=a['both_wrong'];d=a['disagreements']
        check(k==a['pairs'] and ints([common,d]) and d+2*common==sum(err[i]+err[j] for i,j in group),'overlap identity')
        check(0<=a['mean_jaccard']<=1 and math.isclose(a['expected_mean_common'],sum(err[i]*err[j] for i,j in group)/(k*n),abs_tol=1e-10),'expected')
    return q

def main():
    f=BASE/'results.json';d=read(f);check(h(f)==PIN and d['bindings']==h(BASE/'bindings.json') and d['method']==h(BASE/'overlap.py'),'input pins');s=read(BASE/'bindings.json');check(h(BASE/'DESIGN.md')==s['design'] and len(s['studies'])==6,'design');q=verify(d)
    print('43 unique endpoints,',q['decisions'],'stored decisions, 903 distinct pairs. Unanimous misses:',q['grid'][2][2]);print('Rows: 16 related endpoints. Columns: 27 alternatives. Right/mixed/wrong:',q['grid'])
    for t,u in q['pairs'].items():print(t,u['pairs'],'pairs, mean disagreement %',round(100*u['disagreements']/u['pairs']/872,4))
if __name__=='__main__':main()

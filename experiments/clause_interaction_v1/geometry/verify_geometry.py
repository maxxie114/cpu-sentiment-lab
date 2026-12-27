"""Public stdlib check of each paired measurement from two independent reductions."""
import itertools,math,json,argparse
from pathlib import Path
import geometry as g
import distance_check as alt

BASE=Path(__file__).resolve().parent
DISTANCE_PIN='2dc48010345418f489f3cf1d1751bd275d149a59a29aefdba6bb0958319ef83f'
SIZES={'positions':16384,'norms':5120,'block1':526080,'block2':526080,'block3':526080,'classifier':197378}

def check(ok,why):
    if not ok:raise ValueError(why)

def same(x,y):
    if isinstance(x,dict):
        check(set(x)==set(y),'keys')
        for k in x:same(x[k],y[k])
    elif isinstance(x,list):
        check(len(x)==len(y),'list')
        for a,b in zip(x,y):same(a,b)
    elif isinstance(x,float):check(type(y) in (float,int) and math.isfinite(y) and math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-11),'measurements')
    else:check(type(x)==type(y) and x==y,'metadata')

def verify(r,q):
    check(r['pins']==g.PINS and q['aggregate']==alt.PIN and r['states']==q['states']==16 and r['matched_endpoints']==q['terminal_bundles']==4 and q['intermediate_payloads']==12,'inventory')
    check(r['arm_order']==list(g.NAMES) and q['order']==['parent',*g.NAMES] and r['fixed_token_parameters']==7813632,'model order')
    check(r['steps']==list(g.STEPS) and set(r['geometry'])==set(q['distances_squared'])==set(map(str,g.STEPS)),'steps')
    errors=[]
    for tag,measures in r['geometry'].items():
        v=q['distances_squared'][tag];check(set(v)==set(measures)=={'all',*g.GROUPS},'groups')
        for name,b in measures.items():
            d=v[name];check(len(d)==10 and all(type(x) is float and math.isfinite(x) and x>=0 for x in d),'squared distances')
            m=[[0.]*5 for _ in range(5)]
            for (i,j),x in zip(itertools.combinations(range(5),2),d):m[i][j]=m[j][i]=x
            mat=alt.recover(m);z=b['gram'];errors.extend(abs(mat[i][j]-z[i][j]) for i,j in itertools.product(range(4),repeat=2))
            size=sum(SIZES.values()) if name=='all' else SIZES[name];same(g.report(mat,size),b)
            # A second algebraic identity: the sum of four marginal displacements
            # fixes total energy, and the two paired distances fix A + X energy.
            check(abs(sum(d[:4])/4-b['energy'])<1e-10,'energy')
            check(abs((d[4]+d[9])/8-(b['norm']['A']**2+b['norm']['X']**2))<1e-10,'paired distances')
        for k in range(10):check(abs(sum(v[u][k] for u in g.GROUPS)-v['all'][k])<1.e-10,'additivity')
    check(len(errors)==q['compared_entries']==448 and max(errors)==q['max_abs_gram_error'] and max(errors)<1.e-10,'reduction error')
    same(g.gate(r['geometry']['284']['all']),r['terminal_rule']);return r['terminal_rule']

def main(evidence=None):
    r=g.read(g.pinned(BASE/'geometry.json',alt.PIN));q=g.read(g.pinned(BASE/'distances.json',DISTANCE_PIN));g.pinned(BASE/'DESIGN.md',g.PINS['design']);g.pinned(BASE/'geometry.py',r['source']);g.pinned(BASE/'distance_check.py',q['source'])
    if evidence:
        check(not evidence.is_symlink(),"linked reference");evidence=evidence.resolve(strict=True)
        for k in ('freeze','protocol','execution'):g.pinned(evidence/(k+'.json'),g.PINS[k])
        print('Prior protocol, freeze and execution match.')
    rule=verify(r,q);print('Checked 28 group/epoch summaries, 280 distances and 448 matrix entries. No inference or accuracy calculation.')
    for s in g.STEPS:
        t=r['geometry'][str(s)]['all'];print(s,'D cosine',round(t['differential_cos'],6),'G fraction',round(t['fractions']['G'],6),'A fraction',round(t['fractions']['A'],6),'retained',round(t['retained'],6))
    print('Eligible only for separate study:',rule['eligible'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path);main(p.parse_args().evidence)

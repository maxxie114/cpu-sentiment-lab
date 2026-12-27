"""Public lock verification. No machine-learning stack or private files required."""
from pathlib import Path
import argparse,json,hashlib,math
BASE=Path(__file__).resolve().parent
LOCK='c39207a90839885cf1cbf78c9ec7102883e0786b1cbdad9c777ac81d5427b431'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(v,w):
    if not v:raise ValueError(w)
def verify(prior=None,geometry=None,screen=None):
    f=BASE/'protocol.json';need(sha(f)==LOCK,'lock');q=read(f)
    need(len(q['source'])==5 and all(sha(BASE/'center-source'/k)==h for k,h in q['source'].items()),'source')
    need(q['step']==284 and q['scale']==.5 and q['seeds']==[557,563] and q['endpoints']==[f'{s}-{mode}' for s in q['seeds'] for mode in ('plus','minus')],'scope')
    need(q['primary']=='plus_minus_parent' and q['contrasts']==['plus_minus_parent','minus_minus_parent','plus_minus_minus','plus_minus_true','minus_minus_null'] and q['rng']==20270104 and q['draws']==20000,'design')
    need(q['parent']=='old-l2sp-461' and q['nominee']=='unchanged seed201' and not q['original_test_opened'] and len(set(q['inputs'].values()))==5,'origin')
    if prior:
        for k,h in q['prior'].items():need(sha(prior/(k+'.json'))==h,'previous '+k)
        old=read(prior/'protocol.json');frozen=read(prior/'freeze.json');need(q['inputs']=={'parent':old['parent_model'],**{k:v['endpoint'] for k,v in frozen['arms'].items()}},'identities')
        need(all(old[k]==q[k] for k in ['reserved_digest','arch','rows','ordered_inputs','parent_report','parent_prediction']),'inputs')
    if geometry:
        need(sha(geometry/'geometry.json')==q['geometry'] and sha(geometry/'distances.json')==q['distances'],'measurement hashes')
        r=read(geometry/'geometry.json');d=read(geometry/'distances.json');g=r['geometry']['284']['all']
        need(r['terminal_rule']['eligible'] and g['differential_cos']>=.5 and g['fractions']['G']>=.25 and g['retained']>=.75 and r['pins']['freeze']==q['prior']['freeze'],'eligibility')
        for k,j,tag in [('557',4,'D1'),('563',9,'D2')]:
            x=q['original_squared'][k];need(x==d['distances_squared']['284']['all'][j] and math.isclose(x,g['norm'][tag]**2,rel_tol=1e-12),'distance')
    if screen:need(sha(screen/'protocol.json')==q['screen'] and read(screen/'protocol.json')['roster']['reserved_digest']==q['reserved_digest'],'screen')
    print('Five locked files, five existing identities, four planned models, five fixed contrasts. No model score.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('prior','geometry','screen'):p.add_argument('--'+k,type=Path)
    verify(**vars(p.parse_args()))

"""Standard-library controls. All identities below refer to training-only evidence."""
import argparse,json
from pathlib import Path
import verify_design as d
from verify_design import pin,sha,need,load,valid,VIEWS,BLOCKS,OLD,HERE,ROOTS,ROWS,FIT
PLAN='cee45e9aa79e01e196c3dafd0112ad38e6585d933259aa5d694c1eb23d243209'
PRIOR='a0c6eb12f2a1ba9a08f5ff7cd9b64e2853ab36a8f004853696f7eef274f4a611'
JOINT='d85909bfc2b8024b4a4aa1615cb2a2a688fd6e322820a7dac65e5fe572e6efd7'
RESULT='7d83fe4d439d18d4c7249392737349232bb40e60d66de1defabc4fbcacce9a09'
PREVIOUS={'linear.py':d.LINEAR,'verify_design.py':'2c417810f20680f19e2831230d848ffaa94facaa05be00679243c72efdba260e','grouped.py':'ac343c4e7d7fac6acf5c3d5a466243ccc03b7868c9a6e1fe3c36e8abebd3a4c5','compare.py':'830e0764ab4bf45f01300a242c3b94e51adc572da259af05f4501283b0a4a625'}
CODE=[*PREVIOUS,'PLAN.md','check_plan.py','restore_rows.py','contrast.py','test_policy.py']
ADDS=[4482,3381,3511,3382,3319];SIZES=[57450,56349,56479,56350,56287];POOL=18075;GROUPS=5213;SEEDS={'all':20270113,'common':20270114};DEFICIT={'ratio':67,'plain':54}

def prior(grouped,structural,lexical,membership):
    ext=d.parents(lexical,structural,membership);s=load(grouped/'protocol.json',PRIOR);f=load(grouped/'freeze.json',JOINT);r=load(grouped/'results.json',RESULT)
    d.validate(s,ext);need(all(s['source'][k]==t for k,t in PREVIOUS.items()) and f['protocol']==r['protocol']==PRIOR and r['freeze']==JOINT and set(f['records'])==set(s['cells']),'grouped source')
    for v in VIEWS:
        t=r['paired']['all'][v];need(t['net']==-DEFICIT[v] and t['historical']['n']==d.N and r['all_grouped'][v]['n']==ROOTS,'known denominators')
    return s,f,r,ext

def constants():
    return dict(name='rootless-addback-v1',plan=PLAN,base=d.BASE,earlier_design=PRIOR,earlier_freeze=JOINT,earlier_results=RESULT,lexical=d.LEX,lexical_freeze=d.FROZEN,graph=d.GRAPH,allocation=d.SPLIT,membership=d.SEAL,
                primary='restored_minus_grouped_ratio_6047',common_threshold=34,previous_deficit=DEFICIT,old=list(OLD),cells=d.constants()['cells'],penalty=.25,views=list(VIEWS),seeds=SEEDS,draws=d.DRAWS,
                original_test_opened=False,original_dev_opened=False,teacher_outputs=False,neural_models=0,reserve=d.FLOOR,admission=d.MINIMUM,cap=d.CAP)

def validate(s,parents=None):
    need(all(d.encode(s[k])==d.encode(t) for k,t in constants().items()),'design lock')
    need(set(s['source'])==set(CODE) and s['source']['PLAN.md']==PLAN and all(s['source'][k]==t for k,t in PREVIOUS.items()),'source lock')
    need(s['rootless_components']==13889 and s['rootless_rows']==POOL and s['root_components']==GROUPS and s['max_roots']==436 and s['shared_components']==0 and s['crossing_edges']==0,'isolation')
    b=s['blocks'];need(set(b)==set(BLOCKS) and [b[k]['added'] for k in BLOCKS]==ADDS and [b[k]['fit'] for k in BLOCKS]==SIZES,'add-back counts')
    tags=[]
    for j,k in enumerate(BLOCKS):
        t=b[k];need(t['queries']==d.SIZES[j] and t['fit_roots']==ROOTS-t['queries'] and t['fit']==FIT+t['added'] and t['held_with_roots']==ROWS-t['fit'] and t['eligible_in_fit']==POOL,'invariant roots')
        tags.extend(t[x] for x in ('query_hash','fit_hash','baseline_hash','addition_hash'))
        if parents:
            prev=parents[0]['split']['blocks'][k];need(prev['query_hash']==t['query_hash'] and prev['fit_hash']==t['baseline_hash'] and prev['rootless_withheld']==t['added'],'original block')
    need(sum(t['added'] for t in b.values())==POOL and sum(t['queries'] for t in b.values())==ROOTS and sum(t['held_with_roots'] for t in b.values())==ROWS-POOL and len(set(tags))==20 and all(valid(t) for t in tags),'membership inventory')
    need(all(valid(s[x]) for x in ('common_map','full_map','rootless_hash')),'group commitments')
    if parents:need(s['common_map']==parents[0]['group_map'] and s['runtime']==parents[0]['runtime'],'previous scope')

def references(grouped=None,structural=None,lexical=None,membership=None):
    need(len({x is None for x in [grouped,structural,lexical,membership]})==1,'provide all four parents');return prior(grouped,structural,lexical,membership) if grouped else None

def run(grouped=None,structural=None,lexical=None,membership=None,root=HERE):
    p=json.loads((root/'protocol.json').read_bytes());validate(p,references(grouped,structural,lexical,membership))
    for n,v in p['source'].items():pin(root/n,v)
    print('Verified five unchanged query sets, 18,075 planned add-backs and ten fixed cells.' if grouped else 'Checked design, source hashes and block arithmetic.');return p

def parser():
    u=argparse.ArgumentParser()
    for k in ('grouped','structural','lexical','membership'):u.add_argument('--'+k,type=Path)
    return u
if __name__=='__main__':run(**vars(parser().parse_args()))

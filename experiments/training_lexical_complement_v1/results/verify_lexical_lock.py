"""Standard-library check of lexical complementarity design and optional parent archives."""
from pathlib import Path
import argparse,json,hashlib
HERE=Path(__file__).resolve().parent
LOCK='fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba'
POL=('matched_block','purged');SEEDS=(601,607)

def need(b,s):
    if not b:raise ValueError(s)

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def validate(s):
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['original_test_opened'] is False and s['original_dev_opened'] is False and s['teacher_outputs'] is False,'scope')
    need(s['penalty']==.25 and s['views']==['ratio','plain'] and s['gate_net']==121 and s['primary']=='ratio_pool_minus_student' and s['draws']==20000 and s['rng']==20270108 and s['seed_order']==list(SEEDS),'methods')
    fs=s['folds'];need([z['n'] for z in fs]==[1175,1244,1205,1209,1214] and sum(z['n'] for z in fs)==6047 and len({z['indices'] for z in fs})==5,'query panel')
    need(set(s['controls'])=={f'{i}-{seed}-matched_block' for i in range(5) for seed in SEEDS} and all(len({v[k] for v in s['controls'].values()})==10 for k in ('cache','model')),'controls')
    tags=set();residual=[]
    for i,f in enumerate(fs):
        need(i==f['fold'] and set(f['methods'])==set(POL),'fold IDs');a,b=[f['methods'][v] for v in POL];need(b['residual']==0 and a['n_fit']-b['n_fit']==a['residual']==b['excluded']-a['excluded'] and b['n_fit']==6047-f['n']+60163-b['excluded'],'purge');residual.append(a['residual']);tags.update((a['fit_hash'],b['fit_hash']))
        need((a['fit_hash']==b['fit_hash'])==(i==0),'duplicate treatment')
        for t in SEEDS:need(s['controls'][f'{i}-{t}-matched_block']['earlier']['n']==f['n'],'cached population')
    need(residual==[0,2,2,1,1] and 2*len(tags)==s['unique_fits']==18 and sum(f['methods']['purged']['excluded'] for f in fs)==40370,'rosters')

def external(s,sparse=None,previous=None):
    if sparse:
        need(h(sparse/'aggregate.json')==s['prior'] and h(sparse/'span_probe.py')==s['dependency'],'PR53');z=read(sparse/'aggregate.json');need(z['manifest']==s['manifest'],'roster pin')
        for f in s['folds']:
            parent=z['folds'][f['fold']]
            for k,new in f['methods'].items():
                old=parent['methods'][k];need((old['fit_hash'],old['n_fit'],old['dropped'])==(new['fit_hash'],new['n_fit'],new['excluded']),'historical fit IDs')
    if previous:
        for key,pin in s['pins'].items():need(h(previous/(key+'.json'))==pin,'PR55 '+key)
        prior,fr,rc,q=[read(previous/(k+'.json')) for k in ('protocol','freeze','receipt','report')];need(prior['no_teacher'] is True and prior['prior']==s['prior'],'student provenance')
        for f in s['folds']:
            p=prior['folds'][f['fold']];need(p['query_indices']==f['indices'] and p['methods']['matched_block']['fit_hash']==f['methods']['matched_block']['fit_hash'],'same matched data')
        for name,v in s['controls'].items():need(v==dict(cache=rc['caches'][name],model=fr['arms'][name]['model'],earlier=q['models'][name]),'earlier student')

def run(sparse=None,previous=None):
    p=HERE/'protocol.json';need(h(p)==LOCK,'protocol');s=read(p);need(len(s['source'])==5 and all(h(HERE/'nb-complement'/k)==v for k,v in s['source'].items()),'source');validate(s);external(s,sparse,previous)
    print('5 training folds, 9 distinct fit sets, 18 planned fits, 10 cached student endpoints. No new scores.')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sparse',type=Path);a.add_argument('--previous',type=Path);run(**vars(a.parse_args()))

"""Portable lexical transfer lock verifier. Public records only."""
from pathlib import Path
import json,hashlib,argparse,math
ROOT=Path(__file__).resolve().parent;PIN='7f133e46b122c4632ad7f3da3ad94f5d79d5c58881cdfc87130ad71547f5bb8f'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(b,msg):
    if not b:raise ValueError(msg)

def verify(s):
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['arch']==dict(dropout=.12,heads=4,layers=2,lexical=32,max_len=64,vocab_size=30522,width=64),'architecture')
    need(s['parameters']==1062786 and s['training_parameters']==s['parameters']+768*32 and s['teacher_supervision'] is True and s['original_dev_opened'] is False and s['original_test_opened'] is False and s['nominee']=='unchanged seed201','scope')
    b=s['basis'];v=s['sample'];t=v['methods']['matched_block'];need(v['fold']==0 and v['query_count']==1175 and t['n']==56863 and t['exposed_phrases_left']==0 and b['positions']==t['positions']-2*t['n']==621636,'fit rows')
    need(b['shape']==[30522,768] and b['strata']==29 and b['moved_ids']==30522-104 and b['moved_positions']==b['positions'] and 0<=b['max_abs_unit_error']<1e-5 and len(set(b['basis_digests'].values()))==2,'basis')
    need(s['order']==['601-aligned','601-rotated','607-rotated','607-aligned'] and s['batch']==192 and s['epochs']==4 and s['updates']==4752,'arm order')
    need(set(s['initial'])==set(s['train_start'])==set(s['plans'])==set(s['controls'])=={'601','607'} and len(set(s['initial'].values()))==len(set(s['train_start'].values()))==2,'starts')
    for key,p in s['plans'].items():need(len(set(p['epoch_digests']))==4 and p['steps']==1188 and p['per_epoch']==297 and p['checkpoints']==[594,1188] and [r['step'] for r in s['controls'][key]['prefixes']]==p['checkpoints'],'schedule')
    need(s['cap']==180 and s['reservation']==90 and s['state_cap']==13500000 and s['spare']==1000000000 and s['spare']+s['transfers']+s['incidentals']+8*s['state_cap']==1177000000,'budgets')
    need(s['gate_net']==47 and s['primary']=='aligned_minus_rotated' and s['rng']==20270107 and s['draws']==20000,'analysis')

def external(s,previous=None,sparse=None,family=None):
    if family:
        need(h(family)==s['prior_protocol'],'PR58');v=read(family);need(all(s[k]==v[k] for k in ('initial','plans','arch','controls','sample','runtime','parent','sparse')),'PR58 relationships')
    if previous:
        for name,v in s['parent'].items():need(h(previous/(name+'.json'))==v,'PR55 '+name)
        old=read(previous/'protocol.json');ex=read(previous/'execution.json');rc=read(previous/'receipt.json');need(old['folds'][0]==s['sample'] and old['initial']==s['initial'] and old['arch']==s['arch'],'PR54')
        for k,t in s['controls'].items():
            name='0-'+k+'-matched_block';q=ex['arms'][name];need(t['name']==name and t['model']==q['done']['model'] and t['cache']==rc['caches'][name] and s['plans'][k]==old['plans']['0-'+k],'control pins')
            need(t['prefixes']==[{a:r[a] for a in ('trace','step','rng')} for r in q['records']],'control history')
    if sparse:
        need(h(sparse)==s['sparse'],'PR53');prior=read(sparse)['folds'];need([t['fold'] for t in prior if t['methods']['purged']['fit_hash']==t['methods']['matched_block']['fit_hash']]==[0] and prior[0]['methods']['purged']['fit_hash']==s['sample']['methods']['matched_block']['fit_hash'],'unique exact purge')

def run(previous=None,sparse=None,family=None):
    need(h(ROOT/'protocol.json')==PIN,'protocol');s=read(ROOT/'protocol.json');src=ROOT/'lexical-basis';need(len(s['source'])==8 and all(h(src/k)==v for k,v in s['source'].items()),'source');verify(s);external(s,previous,sparse,family)
    t=read(src/'timing.json');need(len(t['timed_widths'])==len(t['measured'])==64 and min(t['measured'])>0 and t['basis']==s['basis'],'timings');a=math.fsum(t['measured'])/64*1188
    need(math.isclose(a,t['arm_seconds']) and math.isclose(a*4,t['total_seconds']) and 1.5*a+12<=180 and .75*a+10<=90 and t['peak_mib']<1200 and t['checkpoint_projection']<13500000,'admission')
    need(t['initial_equal'] and t['synthetic_logit_error']<1e-4 and t['synthetic_merge_error']<1e-5 and t['parameters']==s['training_parameters'],'folding')
    print('Prospective: 4 fits, 4,752 steps, matched starting states, training-only pretrained teacher basis. No measured SST outcome.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('previous','sparse','family'):p.add_argument('--'+n,type=Path)
    run(**vars(p.parse_args()))

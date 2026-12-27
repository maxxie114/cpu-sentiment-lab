"""Check the pre-fit record with the standard library only."""
import json,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PIN='4e4d37bbd565cba7772ccaf7dd5847fd642bb9eb650d688b97986cca596e70c2'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(b,why):
    if not b:raise ValueError(why)

def verify(s):
    w=s['weighting'];v=s['sample'];b=v['methods']['matched_block'];need(v['fold']==0 and v['query_count']==1175 and b['n']==56863==w['n'] and b['exposed_phrases_left']==0,'roster')
    need(w['roots']==4872 and w['families']==4626 and w['eligible']==31577 and w['strata']==110 and w['unequal_slots']==29292 and sum(w[k] for k in ('eligible','roots','unlinked_long','short','multi'))==w['n'],'counts')
    need(w['digests']['rotated']!=w['digests']['family'] and 0<w['weight_min']<1<w['weight_max'] and w['largest_mean_error']<=1e-6 and w['mass_cv']['family']<w['mass_cv']['uniform']<w['mass_cv']['rotated'],'manipulation')
    need(s['order']==['601-family','601-rotated','607-rotated','607-family'] and s['parameters']==1062786 and s['batch']==192 and s['epochs']==4 and s['updates']==4752,'schedule')
    need(set(s['plans'])==set(s['controls'])==set(s['initial'])=={'601','607'} and len(set(s['initial'].values()))==2,'starts')
    for seed,t in s['plans'].items():
        need(t['per_epoch']==297 and t['steps']==1188 and len(set(t['epoch_digests']))==4 and t['checkpoints']==[594,1188] and [r['step'] for r in s['controls'][seed]['prefixes']]==t['checkpoints'],'prefixes')
    need(s['cap']==180 and s['reservation']==90 and s['spare']==1000000000 and s['state_cap']*8+s['spare']+s['transfers']+s['incidentals']==1235000000,'resources')
    need(s['gate_net']==12 and s['rng']==20270106 and s['draws']==20000 and s['primary']=='family_minus_rotated' and s['original_dev_opened'] is False and s['original_test_opened'] is False and s['teacher_supervision'] is False,'scope')
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['nominee']=='unchanged seed201','lineage')

def external(s,previous,sparse=None):
    for k,t in s['parent'].items():need(h(previous/(k+'.json'))==t,'PR55 '+k)
    old=read(previous/'protocol.json');ex=read(previous/'execution.json');rc=read(previous/'receipt.json');fr=read(previous/'freeze.json');need(old['folds'][0]==s['sample'] and old['initial']==s['initial'] and old['arch']==s['arch'],'starts and fold')
    need([q['methods']['matched_block']['exposed_phrases_left'] for q in old['folds']]==[0,2,2,1,1],'unique zero exposure')
    for seed,row in s['controls'].items():
        name='0-'+seed+'-matched_block';need(row['name']==name and row['model']==fr['arms'][name]['model'] and row['cache']==rc['caches'][name] and s['plans'][seed]==old['plans']['0-'+seed],'historical control')
        need(row['prefixes']==[{k:v[k] for k in ('step','trace','rng')} for v in ex['arms'][name]['records']],'historical streams')
    if sparse:
        need(h(sparse)==s['sparse'],'PR53');purge=read(sparse)['folds'];need([j for j,r in enumerate(purge) if r['methods']['purged']['fit_hash']==old['folds'][j]['methods']['matched_block']['fit_hash']]==[0],'PR53 exact purging')

def run(previous=None,sparse=None):
    p=ROOT/'protocol.json';need(h(p)==PIN,'protocol');s=read(p);need(len(s['source'])==6 and all(h(ROOT/'family-weight'/k)==v for k,v in s['source'].items()),'source')
    need(read(ROOT/'family-weight/feasibility.json')==s['weighting'],'feasibility');verify(s);need(not sparse or previous,'--sparse also needs --previous')
    if previous:external(s,previous,sparse)
    print('4 fresh models planned, 4,752 updates, 8 states. 31,577 eligible fit rows. Historical controls: cached only. No outcome.')
    if previous:print('PR55 evidence and both historical prefixes verified.', 'PR53 memberships verified.' if sparse else '')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path);p.add_argument('--sparse',type=Path);run(**vars(p.parse_args()))

"""Public standard-library protocol checker with optional comparison to the parent archives."""
from pathlib import Path
import hashlib,math,json,argparse
ROOT=Path(__file__).resolve().parent
LOCK='1934ada7f0022774982ef4a0213ed0030c02e2781695f41c3a334ab8ff971a34'
SEEDS=('601','607');CONTROL=('aligned','rotated','uniform')

def need(b,msg):
    if not b:raise ValueError(msg)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def load(p,key):need(h(p)==key,'identity '+p.name);return read(p)
def validate(s):
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['name']=='plain-rank-v1' and s['original_dev_opened'] is False and s['original_test_opened'] is False and s['nominee']=='unchanged seed201','scope')
    need(s['fold']==1 and s['fit']==56718 and s['queries']==1244 and s['groups']==1070 and s['singletons']==112,'cohort')
    need(s['order']==['1-'+seed+'-plain_rank' for seed in SEEDS] and s['cached_controls']==['1-'+seed+'-'+m for seed in SEEDS for m in CONTROL] and set(s['initial'])==set(SEEDS),'arms')
    need(s['per_arm']==1184==2*s['midpoint'] and s['parameters']==1062786 and s['cap']==180 and s['window']==90 and s['storage']==1072500000 and s['spare']==10**9,'budget')
    need(s['primary']=='plain_rank_minus_aligned' and s['plain_view'] is True and s['relative_floor']==.10 and s['slot_floor']==.25 and s['epsilon']==1.e-5 and s['both_solvers'] is True and s['rotation_mean']==.24042803276834465 and s['rotation_changed']==56594,'gate')

def links(s,parent=None,proposal=None,baseline=None,nested=None,lexical=None):
    if proposal:need(h(proposal)==s['proposal'],'proposal')
    for p,k in [(baseline,'baseline'),(nested,'pilot_spec'),(lexical,'lexical')]:
        if p:need(load(p,s[k])['base']==s['base'],'base')
    if parent:
        d=parent/'evidence';pr=load(parent/'protocol.json',s['replication']);a=load(d/'audit.json',s['parent_audit']);fr=load(d/'freeze.json',s['parent_freeze']);ex=load(d/'execution.json',s['parent_execution']);t=load(d/'targets.json',s['parent_targets']);f=pr['folds']['1'];old=t['folds']['1']['summary']
        need(a['freeze']==s['parent_freeze'] and fr['execution']==s['parent_execution'] and a['protocol']==t['protocol']==ex['protocol']==fr['protocol']==s['replication'] and a['targets']==ex['targets']==fr['targets']==s['parent_targets'],'parent lineage')
        need(pr['initial']==s['initial'] and pr['base']==s['base'] and pr['parameters']==s['parameters'] and pr['student']==s['baseline'] and pr['pilot']==s['pilot_spec'] and pr['lexical']==s['lexical'],'parent recipe')
        need(s['assignment']==f['inner']['assignment'] and s['ordered']==f['ordered_hash'] and s['membership']==f['fit_hash'] and s['roles']==f['role_digest'] and s['query_hash']==f['query_hash'] and s['queries']==f['queries'] and s['fit']==f['fit'],'slot binding')
        need(old['digests']['aligned']==s['ratio_target'] and old['changed']==s['rotation_changed'] and old['mean_abs_change']==s['rotation_mean'] and old['groups']==s['groups'] and f['rotation']['singleton_groups']==s['singletons'],'target links')
        for seed in SEEDS:
            arms=[ex['arms'][f'1-{seed}-{m}'] for m in CONTROL];need(len({r['done']['trace'] for r in arms})==1 and arms[0]['done']['charged_s']<90 and f['schedules'][seed]['updates']==s['per_arm'],'time and traces')
        return pr,a,fr,ex,t

def run(**kw):
    s=load(ROOT/'protocol.json',LOCK);validate(s);links(s,**kw);need(set(s['source'])==set('DESIGN.md ordered.py assess.py test_ordered.py stratum.py'.split()),'source paths')
    for k,z in s['source'].items():need(h(ROOT/'rank-code'/k)==z,'bound source')
    print('Fold 1 only; 56,718 fit rows; floor',s['relative_floor']*s['rotation_mean'],'and',math.ceil(s['slot_floor']*s['fit']),'changed slots, both solvers; zero or two new students.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','proposal','baseline','nested','lexical'):p.add_argument('--'+name,type=Path)
    run(**vars(p.parse_args()))

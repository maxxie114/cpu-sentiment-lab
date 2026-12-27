"""Portable checks for the training-only replication. Standard library only."""
from pathlib import Path
import json,hashlib,math,argparse
HERE=Path(__file__).resolve().parent;LOCK='bc9a2cf4ea53541438ac6e68b215b675f31bb201618dc1bd537a4cc33b2cc89f'
FOLDS=(1,2,3,4);SEEDS=('601','607');MODES=('aligned','rotated','uniform')

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(b,s):
    if not b:raise ValueError(s)

def validate(s):
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['nominee']=='unchanged seed201' and s['pretrained_teacher'] is False and s['lexical_supervision'] is True and s['original_dev_opened'] is False and s['original_test_opened'] is False,'scope')
    need(s['primary']=='aligned_minus_rotated' and s['draws']==20000 and s['rng']==20270110 and s['gate_net']==98 and s['gate_folds']==3,'analysis')
    need(s['spare']==1000000000 and s['state_cap']==s['transfers']==13500000 and s['incidentals']==32000000 and s['cap']==180 and s['reservation']==90,'resources')
    need(set(s['folds'])==set('1234') and s['seeds']==[601,607] and set(s['initial'])==set(SEEDS) and len(set(s['initial'].values()))==2 and s['parameters']==1062786 and s['epochs']==4 and s['batch']==192 and s['smoothing']==.035 and s['lexical_fraction']==.35,'model or split')
    exp=[];updates=n=inner=0;hashes=set()
    for k in FOLDS:
        f=s['folds'][str(k)];need(f['fold']==k and f['queries']==[1244,1205,1209,1214][k-1] and f['fit']==[56718,57225,56964,56863][k-1] and f['extra_drops']==[2,2,1,1][k-1] and f['fit_roots']+f['queries']==6047,'outer fit');n+=f['queries'];hashes.add(f['query_hash']);v=f['inner'];g=f['rotation']
        need(sum(v['sizes'])==v['rows']==f['fit'] and len(v['folds'])==len(v['sizes'])==5 and v['distinct_components']>v['singletons']>0 and v['contained_pairs']>0,'components');need(g['movable']+g['singleton_groups']==f['fit'] and g['groups']>=g['singleton_groups'],'rotation')
        for j,r in enumerate(v['folds']):
            need(r['fold']==j and r['query']==v['sizes'][j] and r['query']+r['fit']==f['fit'],'inner roster');inner+=1;hashes.update((r['fit_hash'],r['query_hash']))
        for seed in SEEDS:
            z=f['schedules'][seed];need(z['updates']==4*z['per_epoch']==4*math.ceil(f['fit']/192) and len(set(z['passes']))==4,'schedule');updates+=3*z['updates'];order=MODES if seed=='601' else MODES[::-1];shift=(k-1)%3;exp.extend(f'{k}-{seed}-{m}' for m in order[shift:]+order[:shift])
    need(n==s['queries']==4872 and s['order']==exp and len(set(exp))==24 and updates==s['updates']==28536 and s['inner_fits']==inner==20 and len(hashes)==44,'trial size')

def external(s,pilot=None,sparse=None,student=None,lexical=None):
    if pilot:
        need(h(pilot)==s['pilot'],'pilot pin');q=read(pilot);need(all(s[k]==q[k] for k in ['initial','arch','runtime','base','parameters','sparse','lexical_fraction','smoothing','peak_lr','decay','epochs','batch']) and q['sample']['fold']==0 and q['lexical_protocol']==s['lexical'] and q['parent']['protocol']==s['student'],'same method')
    if sparse:
        need(h(sparse)==s['sparse'],'PR53');q=read(sparse)
        for f in s['folds'].values():
            ref=q['folds'][f['fold']];z=ref['methods'];need(f['queries']==ref['n_query'] and f['fit_hash']==z['purged']['fit_hash'] and f['fit']==z['purged']['n_fit'] and f['extra_drops']==z['matched_block']['n_fit']-f['fit'],'purged membership')
    if student:
        need(h(student)==s['student'],'PR54');q=read(student);need(q['initial']==s['initial'] and q['arch']==s['arch'] and q['no_teacher'] is True,'original student')
        for f in s['folds'].values():
            ref=q['folds'][f['fold']];z=ref['methods']['matched_block'];need(f['query_hash']==ref['query_indices'] and f['fit_hash']!=z['fit_hash'] and z['n']-f['fit']==z['exposed_phrases_left']==f['extra_drops'],'fresh controls needed')
    if lexical:
        need(h(lexical)==s['lexical'],'PR63');q=read(lexical);need(q['penalty']==.25 and q['prior']==s['sparse'] and all(q['folds'][k]['methods']['purged']['fit_hash']==s['folds'][str(k)]['fit_hash'] for k in FOLDS),'lexical recipe and fit rosters')

def run(**kwargs):
    path=HERE/'protocol.json';need(h(path)==LOCK,'protocol');s=read(path);root=HERE/'nr-code';need(len(s['source'])==6 and all(h(root/k)==t for k,t in s['source'].items()),'source');validate(s);external(s,**kwargs);plan=read(root/'rosters.json');need(plan['budget']==1369500000 and plan['steps']==s['updates'] and plan['students']==24 and plan['inner_classifiers']==20,'preflight')
    for v in plan['remaining_folds']:need(all(s['folds'][str(v['fold'])][k]==x for k,x in v.items()),'prior roster commitments')
    print('Verified 4 training folds, 4,872 omitted roots, 20 inner classifiers and 24 fresh students; 28,536 planned updates. No outcomes.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['pilot','sparse','student','lexical']:p.add_argument('--'+k,type=Path)
    run(**vars(p.parse_args()))

"""Portable pre-fit and parent-file checks. No runtime model or data inputs."""
from pathlib import Path
import hashlib,json,math,argparse
HERE=Path(__file__).resolve().parent;PIN='4f1e018afe57c616a93b3914460b83d3a419cbb28aa8828e2647c41e105e2551'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(b,s):
    if not b:raise ValueError(s)

def verify(s):
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['pretrained_teacher'] is False and s['training_lexical_targets'] is True and s['original_dev_opened'] is False and s['original_test_opened'] is False and s['nominee']=='unchanged seed201','scope')
    z=s['structure'];x=z['components'];v=z['rotation'];f=s['sample'];b=f['methods']['matched_block'];need(f['fold']==b['exposed_phrases_left']==0 and f['query_count']==1175 and b['n']==x['rows']==56863,'outer roster')
    need(x['sizes']==[11373,11373,11373,11372,11372] and sum(x['sizes'])==x['rows'] and len(x['folds'])==5 and x['contained_pairs']==146750 and x['bag_links']==26 and x['distinct_components']==18611 and x['largest']==182,'components')
    need(v['groups']==1066 and v['movable']==56766 and v['movable']+v['singleton_groups']==x['rows'],'control strata')
    need(len({t[k] for t in x['folds'] for k in ('fit_hash','query_hash')})==10,'inner distinct')
    for i,t in enumerate(x['folds']):need(i==t['fold'] and x['sizes'][i]==t['query'] and t['fit']+t['query']==x['rows'],'inner folds')
    need(s['order']==['601-aligned','601-rotated','607-rotated','607-aligned'] and s['alpha']==.25 and s['lexical_fraction']==.35 and s['smoothing']==.035 and s['parameters']==1062786,'loss and model')
    need(set(s['plans'])==set(s['initial'])==set(s['controls'])=={'601','607'} and len(set(s['initial'].values()))==2,'starts')
    for seed,p in s['plans'].items():need(p['steps']==1188 and p['per_epoch']==297 and p['checkpoints']==[594,1188] and p['checkpoints']==[v['step'] for v in s['controls'][seed]['prefixes']] and len(set(p['epoch_digests']))==4,'trace boundaries')
    need(s['updates']==4752 and s['batch']==192 and s['epochs']==s['states']==4 and s['state_cap']==13500000 and s['cap']==180 and s['reservation']==90 and s['spare']==1000000000 and s['spare']+4*s['state_cap']+s['transfers']+s['incidentals']==1079500000,'storage')
    need(s['primary']=='aligned_minus_rotated' and s['draws']==20000 and s['rng']==20270109 and s['gate_net']==24,'outcome design')

def external(s,previous=None,sparse=None,family=None,lexical=None):
    if family:
        need(h(family)==s['prior_protocol'],'PR58 pin');x=read(family);need(all(x[k]==s[k] for k in ('base','initial','sample','plans','arch','controls','runtime','parent','sparse')),'PR58 controls')
    if lexical:
        need(h(lexical/'protocol.json')==s['lexical_protocol'] and h(lexical/'nb-complement/linear.py')==s['lexical_source'],'lexical files');z=read(lexical/'protocol.json');need(z['source']['linear.py']==s['lexical_source'] and z['penalty']==s['alpha'] and z['pins']=={k:v for k,v in s['parent'].items() if k!='execution'},'lexical recipe')
        need(z['folds'][0]['methods']['purged']['fit_hash']==z['folds'][0]['methods']['matched_block']['fit_hash']==s['sample']['methods']['matched_block']['fit_hash'],'outer fit')
    if previous:
        for k,v in s['parent'].items():need(h(previous/(k+'.json'))==v,'PR55 '+k)
        q=read(previous/'protocol.json');x=read(previous/'execution.json');rc=read(previous/'receipt.json');need(q['folds'][0]==s['sample'] and q['initial']==s['initial'] and q['arch']==s['arch'],'original protocol')
        for seed,v in s['controls'].items():
            k='0-'+seed+'-matched_block';need(v['name']==k and v['model']==x['arms'][k]['done']['model'] and v['cache']==rc['caches'][k] and q['plans']['0-'+seed]==s['plans'][seed],'uniform endpoints')
            need(v['prefixes']==[{key:z[key] for key in ('step','trace','rng')} for z in x['arms'][k]['records']],'uniform prefixes')
    if sparse:
        need(h(sparse)==s['sparse'],'PR53 pin');m=read(sparse)['folds'];need([z['fold'] for z in m if z['methods']['matched_block']['fit_hash']==z['methods']['purged']['fit_hash']]==[0] and m[0]['methods']['purged']['fit_hash']==s['sample']['methods']['matched_block']['fit_hash'],'complete span removal')

def run(**kwargs):
    path=HERE/'protocol.json';need(h(path)==PIN,'lock');s=read(path);root=HERE/'nested-student';need(len(s['source'])==9 and all(h(root/k)==v for k,v in s['source'].items()),'source');verify(s);external(s,**kwargs);need(read(root/'structure.json')==s['structure'],'input census');q=read(root/'timing.json');n=math.fsum(q['seconds'])/64*1188
    need(len(q['seconds'])==len(q['widths'])==64 and min(q['seconds'])>0 and n*1.5+12<=180 and n*.75+10<=90 and math.isclose(n,q['projected_s']) and q['peak_mib']<1200 and q['state_bytes']<13500000,'synthetic admissions')
    print('Verified 5 component folds, 56,863 prospective targets, 4 planned students and terminal-only recovery. No study scores.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['previous','sparse','family','lexical']:p.add_argument('--'+key,type=Path)
    run(**vars(p.parse_args()))

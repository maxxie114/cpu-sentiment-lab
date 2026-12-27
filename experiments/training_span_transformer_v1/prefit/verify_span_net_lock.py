"""Standard-library lock verification; training and data not required."""
from pathlib import Path
import argparse,json,hashlib,math
BASE=Path(__file__).resolve().parent
LOCK='4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f'

def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def r(f):return json.loads(f.read_bytes())
def need(b,msg):
    if not b:raise ValueError(msg)

def verify(prior=None):
    path=BASE/'protocol.json';need(h(path)==LOCK,'lock');s=r(path);src=BASE/'span-net';need(len(s['source'])==7 and all(h(src/k)==v for k,v in s['source'].items()),'sources')
    q=r(src/'timing.json');need(q['folds']==s['folds'] and q['arch']==s['arch'] and q['parameters']==s['parameters']==1062786,'pilot')
    need(s['seeds']==[601,607] and len(set(s['initial'].values()))==2 and s['policies']==['matched_block','placebo'] and s['epochs']==4 and s['batch']==192,'training')
    need(s['order']==[f'{k}-{seed}-{arm}' for k in range(5) for j,seed in enumerate(s['seeds']) for arm in (s['policies'] if (k+j)%2==0 else s['policies'][::-1])],'order')
    need(s['rows']==sum(x['query_count'] for x in s['folds'])==6047 and s['primary']=='placebo_minus_matched_block' and s['draws']==20000 and s['rng']==20270105,'analysis')
    need(s['original_dev_opened'] is False and s['original_test_opened'] is False and s['no_teacher'] is True and s['nominee']=='unchanged seed201','scope')
    need(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and len(s['folds'])==5 and len(s['plans'])==10,'base')
    if prior:
        need(h(prior/'aggregate.json')==s['prior'] and h(prior/'span_probe.py')==s['prior_source'] and h(prior/'prior-readout.json')==s['root_reference'],'earlier hashes');b=r(prior/'aggregate.json');need(s['manifest']==b['manifest'],'input roster')
    updates=0;matched=0;exposed=0
    for k,v in enumerate(s['folds']):
        a,p=[v['methods'][x] for x in s['policies']];need(v['fold']==k and a['fit_hash']!=p['fit_hash'] and a['ordered_hash']!=p['ordered_hash'] and all(a[m]==p[m] for m in ('n','positive','positions')),'matched rosters')
        need(p['exposed_phrases_left']-a['exposed_phrases_left']==v['matched'],'exchange counts');matched+=v['matched'];exposed+=p['exposed_phrases_left']
        if prior:
            old=b['folds'][k];need(v['query_count']==old['n_query'] and v['matched']==old['n_matched'] and p['exposed_phrases_left']==old['n_exposed'],'earlier counts')
            for arm,z in v['methods'].items():need(z['fit_hash']==old['methods'][arm]['fit_hash'] and z['n']==old['methods'][arm]['n_fit'],'earlier fit indices')
        for seed in s['seeds']:
            plan=s['plans'][f'{k}-{seed}'];m=math.ceil(a['n']/192);need(plan['per_epoch']==m and plan['steps']==4*m and plan['checkpoints']==[2*m,4*m] and len(set(plan['epoch_digests']))==4,'schedule');updates+=8*m
    need(updates==s['updates']==23776 and matched==40364 and exposed==40370,'study size')
    need(len(q['seconds'])==len(q['widths'])==48 and all(math.isfinite(t) and t>0 for t in q['seconds']),'pilot sample')
    mean=sum(q['seconds'])/48;longest=max(p['steps'] for p in s['plans'].values())*mean
    need(math.isclose(longest,q['arm_projection_s']) and math.isclose(mean*updates,q['all_projection_s']) and longest*1.5+12<=s['arm_cap_s']==180 and longest*.75+10<=s['reservation_s']==90,'time guard')
    need(q['peak_mib']<1200 and q['checkpoint_bytes']<=s['checkpoint_cap']==13500000 and s['spare_bytes']==1000000000,'space')
    print('Locked 7 study files; 10 paired schedules, 20 model fits, 23,776 planned updates, 40 full states. No study scores.')
    if prior:print('All ten training memberships match the previous sparse audit.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path);verify(p.parse_args().prior)

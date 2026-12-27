"""Outcome-free roster and resource check for prospective folds 1–4. No students or scoring calls."""
from pathlib import Path
import hashlib,json,math
import components as cc
import span_probe as p
import net_core as c

LOCK='4f1e018afe57c616a93b3914460b83d3a419cbb28aa8828e2647c41e105e2551'
BASE='4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f'

def fold(data,prior,s,j):
    roots,ry,folds,words,labels=data;total=len(roots);allrows=roots+words;v=c.make_fold(*data,j,prior['folds'][j]);cc.need(v['proof']==s['folds'][j] and j in (1,2,3,4),'prior fold')
    q=v['query'];queries=[roots[i] for i in q];exposed,count=p.trie_check(queries,words);cc.need((exposed,count)==p.exposed(queries,words),'rebuild');old=v['pair']['matched_block'];ids=[i for i in old if i<total or i-total not in exposed];record=prior['folds'][j]['methods']['purged'];n=len(ids)
    cc.need(n==record['n_fit'] and len(set(ids))==n and cc.digest(sorted(ids))==record['fit_hash'] and set(ids).isdisjoint(q) and set(ids)<set(old),'purge')
    cc.need(len(old)-n==s['folds'][j]['methods']['matched_block']['exposed_phrases_left'] and not set(exposed).intersection(i-total for i in ids if i>=total),'remaining phrases')
    rows=[allrows[i] for i in ids];isroot=[i<total for i in ids];y=[int(ry[i]) if i<total else labels[i-total] for i in ids];inner,proof=cc.split(rows);order,rot=cc.rotate(rows,isroot,y,inner);lens=[len(z)+2 for z in rows];schedules={}
    for seed in c.SEEDS:
        plans=[c.batches(lens,j,seed,e) for e in range(4)];schedules[str(seed)]=dict(per_epoch=len(plans[0]),updates=sum(len(b) for b in plans),passes=[c.digest(b) for b in plans]);cc.need(all(len(b)==math.ceil(n/192) for b in plans),'epochs')
    return dict(fold=j,queries=len(q),fit=n,extra_drops=len(old)-n,fit_hash=cc.digest(sorted(ids)),ordered_hash=cc.digest(ids),inner=proof,rotation=rot,query_hash=cc.digest(q),schedules=schedules)

if __name__=='__main__':
    s=p.read(p.pin(Path('sn-results-download/evidence/protocol.json').resolve(),BASE));t=p.read(p.pin(Path('ns-prefit-download/protocol.json').resolve(),LOCK));p.pin(Path(cc.__file__),t['source']['components.py']);p.pin(Path(c.__file__),s['source']['net_core.py']);p.pin(Path(p.__file__),s['prior_source']);z=p.read(p.pin(p.HERE/'aggregate.json',s['prior']));a=p.load(Path('teacher-v1').resolve());plans=[]
    for j in (1,2,3,4):
        r=fold(a,z,s,j);plans.append(r);print('fold',j,'queries',r['queries'],'purged fit',r['fit'],'additional excluded',r['extra_drops'],'components',r['inner']['distinct_components'],'inner sizes',r['inner']['sizes'],'steps per fit',r['schedules']['601']['updates'],flush=True)
    cc.need(sum(z['extra_drops'] for z in plans)==6 and sum(z['queries'] for z in plans)==4872,'replication scope');budget=1000000000+24*13500000+13500000+32000000
    result=dict(remaining_folds=plans,students=24,inner_classifiers=20,steps=sum(q['updates']*3 for z in plans for q in z['schedules'].values()),budget=budget,scope='Design feasibility only, no new fit or scoring. Old cached ordinary students are not valid matched comparators on the changed rosters.')
    f=Path('nested-replication-preflight/rosters.json');
    with f.open('x') as z:json.dump(result,z,sort_keys=True,indent=2);z.write('\n')
    print('steps',result['steps'],'reserve-inclusive budget',budget,'roster pin',p.h(f))

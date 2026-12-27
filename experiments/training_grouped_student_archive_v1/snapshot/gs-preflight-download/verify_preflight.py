"""Portable, aggregate-only verifier. No NumPy, PyTorch, models or dataset needed."""
from pathlib import Path
import argparse,math,json
from collections import Counter
import contracts as c
from contracts import ROOT,check,valid,sha,load,pin,SEEDS,ROOTS,FIT,TOTAL
SEAL='0b3cc24561232e80fa3d37ff194a2fc550714b1e1886f55ebc6383e91271db0b'

def validate_contract(r):
    check(r['plan']==c.PLAN and r['parents']==c.PINS and r['helpers']==c.HELPERS and set(r['sources'])==set(c.SOURCE),'parent seals')
    check(r['scope']=='content-only preflight' and all(r[t] is False for t in ('training_authorized_by_preflight','reference_arrays_opened','predictions_opened')) and all(type(r[t]) is int and r[t]==0 for t in ('models_constructed','teacher_fits','student_fits','scoring_calls')),'no execution')
    v=r['configuration'];check(c.digest(v)==c.digest(c.blueprint()),'plan constants')
    expected=[]
    for k in range(5):
        for s,roles in [(601,['aligned','rotated','uniform']),(607,['uniform','rotated','aligned'])]:
            expected.extend(f'{k}-{s}-{roles[(t+k-1)%3]}' for t in range(3))
    check(v['order']==expected and len(set(expected))==30 and v['arms']==len(expected) and v['reservations']==len(expected)*3,'arm grid')
    check(v['observations']==4*30*FIT==6356160 and v['updates']==len(expected)*math.ceil(FIT/v['batch'])*v['epochs']==33120 and v['analysis']['net_min']==121,'panel size')
    check(v['decisions']==ROOTS*6==36282 and v['per_method']==12094 and v['targets']==FIT*5==264840,'vote count')
    check(v['full_batches']*v['batch']+v['short_batch']==FIT and v['terminal']==2*v['midpoint']==1104 and v['stops']==[276,552,828,1104],'boundaries')
    runtime=r['runtime'];check(runtime['pr27_modules']==73 and runtime['packages_matched']==8 and runtime['helper_count']==runtime['thread_environment']==runtime['pristine_reference_count']==2 and runtime['numpy_build_matched'] is True and runtime['live_tensor_initialization'] is runtime['live_torch_build_check'] is False,'runtime limits')
    check(all(valid(t) for t in [runtime['runtime_commitment'],runtime['pristine_reference_commitment'],r['group_order']]),'runtime commitments')

def validate_blocks(r):
    b=r['blocks'];check(set(b)==set('01234'),'five blocks');allpasses=[];globals_=[];local=[];rosters=[];teacher_total=0;num=0;shuffles=[];dropouts=[]
    for k in range(5):
        z=b[str(k)];outer=z['outer'];q=c.QUERIES[k];check(z['block']==k and outer['queries']==q and outer['fit_roots']==ROOTS-q and outer['fit']==FIT and outer['rows']==TOTAL-FIT,'outer rows')
        check(outer['fit_hash']==z['slot_hash'] and valid(z['lengths_hash']) and 3*FIT<=z['positions']<=64*FIT,'slot order');rosters.extend([outer['fit_hash'],outer['query_hash']])
        check(z['shared_with_outer']==z['split_inner_components']==z['crossing_inner_edges']==0,'separation')
        p=z['inner'];check(p['rows']==FIT and p['distinct_components']+outer['components']==19102 and 0<p['singletons']<p['distinct_components'] and 1<p['largest']<=min(p['sizes']) and valid(p['assignment']),'components')
        check(p['sizes']==[10594,10594,10594,10593,10593] and len(p['folds'])==5 and sum(p['sizes'])==FIT,'inner sizes')
        for j,row in enumerate(p['folds']):
            check(row['fold']==j and row['query']==p['sizes'][j] and row['query']+row['fit']==FIT and row['fit']>0,'inner complement')
            check(0<=row['query_roots']<=row['query'] and 0<=row['fit_roots']<=row['fit'] and row['fit_roots']+row['query_roots']==outer['fit_roots'],'inner root counts')
            local.extend([row['fit_hash'],row['query_hash']]);globals_.extend([row['global_fit'],row['global_query']]);teacher_total+=row['fit'];num+=1
        check(sum(v['query_roots'] for v in p['folds'])==outer['fit_roots'],'inner coverage')
        a=z['rotation_bounds'];sing=a['singletons'];pairs=a['pairs'];other=a['pools']-sing-pairs
        check(min(sing,pairs,other)>=0 and sing+2*pairs+3*other<=FIT and a['minimum_movable']==FIT-sing-2*pairs-other and a['maximum_movable']==FIT-sing and a['maximum_movable']>=42375,'rotation bounds')
        check(set(z['streams'])=={'601','607'},'starts')
        for s in SEEDS:
            seq=z['streams'][str(s)];check(len(seq)==4,'passes')
            for j,w in enumerate(seq):
                check(w['epoch']==j and w['shuffle']==100000*s+100*k+j and w['dropout']==w['shuffle']+10**7,'RNG schedule')
                check(j*276<w['short_step']<=(j+1)*276 and w['peak_width']==64 and z['positions']<=w['padded']<=64*FIT and w['padded']**2<=FIT*w['attention_units'] and w['attention_units']<=64*w['padded'],'batch shapes')
                allpasses.append(w['passes']);shuffles.append(w['shuffle']);dropouts.append(w['dropout'])
    for pool,n in [(rosters,10),(allpasses,40),(globals_,50),(local,50)]:check(len(pool)==len(set(pool))==n and all(valid(v) for v in pool),'unique commitments')
    check(set(local).isdisjoint(globals_) and len(set(shuffles+dropouts))==80,'coordinate systems')
    check(sum(v['outer']['queries'] for v in b.values())==ROOTS and sum(v['outer']['rootless_withheld'] for v in b.values())==18075 and sum(v['outer']['components'] for v in b.values())==19102,'outer coverage')
    # Complete components remain intact, so each edge, singleton and row occurs in exactly four inner graphs.
    for key,n in [('contained_pairs',182648),('bag_links',28),('singletons',13334),('distinct_components',19102)]:
        check(sum(t['inner'][key] for t in b.values())==4*n,'four appearances: '+key)
    check(teacher_total==4*5*FIT==1059360 and num==25 and sum(v['positions'] for v in b.values())%4==0,'teacher counts')

def validate_resources(r):
    storage=r['storage'];check(storage==c.disk(storage['free']) and storage['before_students']==1450500000 and storage['before_targets']==1458500000 and storage['margin_data_bytes']==4237440,'storage guard')
    check(0<r['memory']['anon_plus_kernel']<2**31 and r['memory']['limit']==2**32 and 0<r['memory']['operator_peak_mib']<4096,'preflight memory')
    t=r['timing'];scaled=t['reference_s']*(1104/1188);check(math.isclose(t['scaled_s'],scaled,rel_tol=1e-14) and math.isclose(t['screen_arm_s'],scaled*1.5+12,rel_tol=1e-14) and math.isclose(t['screen_segment_s'],scaled*.75+10,rel_tol=1e-14),'timing scaling')
    check(t['passes'] is (t['screen_arm_s']<=180 and t['screen_segment_s']<=90 and t['reference_peak_mib']<1200 and t['reference_state_bytes']<13500000),'timing guard')

def check_refs(r,refs):
    a,b,c0,l,g,t=refs;check(r['timing']==c.timing(t) and r['runtime']['runtime_commitment']==c.digest(a['runtime']) and r['runtime']['pristine_reference_commitment']==c.digest(a['initial']),'source commitments')
    check(all(x['outer']==g['proposed']['blocks'][k] for k,x in r['blocks'].items()),'PR72 comparison')
    check(all(x['outer']['fit_hash'] not in {f['fit_hash'] for f in c0['folds'].values()} for x in r['blocks'].values()),'no reused comparators')
    check(g['profiles']['all']['root_components']==r['configuration']['analysis']['groups'] and g['profiles']['all']['max_roots']==r['configuration']['analysis']['largest'],'cluster population')

def validate(r,refs=None):
    validate_contract(r);validate_blocks(r);validate_resources(r)
    if refs:check_refs(r,refs)

def summary(r):
    a=list(r['blocks'].values());streams=[v for b in a for s in b['streams'].values() for v in s];teachers=[f for t in a for f in t['inner']['folds']];padded=sum(v['padded'] for v in streams)*3;real=sum(t['positions'] for t in a)*24
    return dict(teacher_fit_rows=sum(t['fit'] for t in teachers),teacher_queries=sum(t['query'] for t in teachers),margin_4k_bytes=2*sum(4096*math.ceil((128+8*t['query'])/4096) for t in teachers),
        inner_min=min(t['query_roots'] for t in teachers),inner_max=max(t['query_roots'] for t in teachers),movable_floor=min(b['rotation_bounds']['minimum_movable'] for b in a),
        positions=real,padded=padded,padding_share=(padded-real)/padded,scaled_student_seconds=r['timing']['scaled_s']*30)

def table_rows(r):
    out=[]
    for k,z in r['blocks'].items():
        b=z['outer'];m=z['inner'];a=z['rotation_bounds'];ns=[x['query_roots'] for x in m['folds']];out.append(f"| {k} | {b['queries']:,} | {b['fit_roots']:,} | {m['distinct_components']:,} | {m['largest']:,} | {min(ns):,}–{max(ns):,} |")
        out.append(f"| {k} | {a['pools']} | {a['singletons']} | {a['pairs']} | {a['minimum_movable']:,} | {a['maximum_movable']:,} |")
        for s in ('601','607'):
            v=z['streams'][s];out.append(f"| {k} | {s} | "+' / '.join(str(q['short_step']) for q in v)+f" | {sum(t['padded'] for t in v):,} |")
    return out

def run(**kwargs):
    check(not kwargs or set(kwargs)==set(c.PINS),'five parent folders');check(len({x is None for x in kwargs.values()})<=1,'supply all parents');refs=c.parents(**kwargs) if kwargs.get('student') else None
    r=load(ROOT/'preflight.json',SEAL);pin(ROOT/'DESIGN.md',c.PLAN);validate(r,refs)
    for k,v in r['sources'].items():pin(ROOT/k,v)
    lines=(ROOT/'README.md').read_text().splitlines();t=table_rows(r);check(len(t)==len(set(t))==20 and all(lines.count(z)==1 for z in t),'table rows');check(json.loads((ROOT/'workload.json').read_bytes())==summary(r),'derived quantities')
    if refs:print('PR54/63/64/66/72 pins, original source functions, timing and five outer memberships verified.')
    print('5 outer blocks, 25 inner splits, 40 pass layouts, 30 planned students and 33,120 proposed updates. No fits.')
    print('Disk at snapshot:',r['storage']['free'],'required before teachers:',r['storage']['before_targets'],'before students:',r['storage']['before_students']);print('Design only; no automatic launch.');return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in c.PINS:p.add_argument('--'+n,type=Path)
    run(**vars(p.parse_args()))

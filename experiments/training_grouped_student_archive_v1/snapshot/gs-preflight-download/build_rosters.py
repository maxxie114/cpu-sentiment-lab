"""One-shot design compiler. Training content and immutable design metadata only.

No model library, labels, predictions, checkpoint reader, training or scoring entry point.
"""
import argparse,fcntl,heapq,json,math,os,platform,resource,shutil,sys,time,hashlib
from importlib.metadata import version
from pathlib import Path
from collections import Counter
import numpy as np
import contracts as c
from contracts import ROOT,check,pin,sha,load,tag,ROOTS,TOTAL,FIT,SEEDS,FOLDS


def independent(parts,fit,n=5):
    """Restrict the full partition; locally re-index; independently heap-allocate it."""
    ix={item:j for j,item in enumerate(fit)};check(len(ix)==len(fit),'duplicate fit ordinal');items=[];seen=set()
    for group in parts:
        keep=sorted(ix[i] for i in group if i in ix)
        if not keep:continue
        check(len(keep)==len(group) and not seen.intersection(keep),'cut component');seen.update(keep)
        blob=np.asarray(keep,dtype='<i4').tobytes();key=hashlib.sha256(b'nested-fit-v1:'+blob).hexdigest();items.append((-len(keep),key,keep[0],keep))
    check(len(seen)==len(ix) and len(items)>=n,'coverage');heap=[(0,i) for i in range(n)];assigned=[-1]*len(ix)
    for neg,_,_,group in sorted(items):
        size,lane=heapq.heappop(heap);heapq.heappush(heap,(size-neg,lane))
        for i in group:assigned[i]=lane
    return assigned,dict(distinct_components=len(items),largest=-min(x[0] for x in items),singletons=sum(x[0]==-1 for x in items))


def membership(fit,assigned,j,expected):
    check(len(fit)==len(set(fit))==len(assigned) and j in FOLDS and set(assigned)==set(FOLDS),'inner domain')
    train=[i for i,lane in enumerate(assigned) if lane!=j];receive=[i for i,lane in enumerate(assigned) if lane==j]
    check(expected==dict(fold=j,query=len(receive),fit=len(train),fit_hash=tag(train),query_hash=tag(receive)),'inner local order')
    t=[fit[i] for i in train];q=[fit[i] for i in receive];check(set(t).isdisjoint(q) and set(t).union(q)==set(fit),'inner global exclusion')
    return dict(**expected,global_fit=tag(t),global_query=tag(q),query_roots=sum(i<ROOTS for i in q),fit_roots=sum(i<ROOTS for i in t))


def cut(rows,parts,links,which,lane,split,cc):
    block=split['blocks'][str(lane)];held={i for i,z in enumerate(which) if z==lane};q=sorted(i for i in held if i<ROOTS);fit=[i for i in range(TOTAL) if i not in held];fitset=set(fit)
    check(len(q)==c.QUERIES[lane] and len(fit)==FIT and tag(fit)==block['fit_hash'] and tag(q)==block['query_hash'],'query and slot order')
    check(len(held)+len(fit)==TOTAL and not any((i in held)!=(j in held) for i,j in links),'outer separation')
    ix=[rows[i] for i in fit];lengths=[len(x)+2 for x in ix];via,info=cc.split(ix);assigned,summary=independent(parts,fit)
    check(via.tolist()==assigned and tag(assigned)==info['assignment'] and all(info[x]==z for x,z in summary.items()),'independent inner allocation')
    check(info['distinct_components']+block['components']==len(parts),'outer restriction');index=dict(zip(fit,assigned));inside=0
    for i,j in links:
        if i in fitset:check(j in fitset and index[i]==index[j],'nested edge');inside+=1
    check(inside==info['contained_pairs']+info['bag_links'],'induced edge census')
    for p in parts:
        lanes={index[i] for i in p if i in fitset};check(len(lanes)<=1 and (bool(lanes)==(p[0] in fitset)),'nested components')
    folds=[membership(fit,assigned,j,row) for j,row in enumerate(info['folds'])]
    check(sum(f['query'] for f in folds)==FIT and sum(f['query_roots'] for f in folds)==block['fit_roots'],'exact coverage')
    inner=dict(info,folds=folds);sizes=Counter((a,fit[i]<ROOTS,lengths[i]-2) for i,a in enumerate(assigned));bounds=c.rotation_bounds(list(sizes.values()))
    check(bounds['maximum_movable']>=math.ceil(.8*FIT),'rotation impossible structurally')
    streams={str(s):c.schedule(lengths,lane,s) for s in SEEDS}
    return dict(block=lane,outer=block,slot_hash=tag(fit),lengths_hash=tag(lengths),positions=sum(lengths),inner=inner,rotation_bounds=bounds,
                streams=streams,shared_with_outer=0,split_inner_components=0,crossing_inner_edges=0)


def metadata(a,s):
    lock=load(a.cache/'lock.json',c.LOCK);source={p.name:sha(p) for p in a.pr27.glob('*.py')};check(len(source)==73 and source==lock['sources']['pr27_source'],'PR27 modules')
    for name,key in s['execution_helpers'].items():pin(a.execution/(name+'.py'),key)
    c.equivalent(Path(c.__file__),a.pr27/'kd_cache.py',('digest',));r=s['runtime'];build=c.digest(json.dumps(np.__config__.show(mode='dicts'),sort_keys=True,default=str))
    check(r['python']==platform.python_version() and r['machine']==platform.machine() and r['kernel']==platform.release() and r['cpu']==next(t.split(':',1)[1].strip() for t in Path('/proc/cpuinfo').read_text().splitlines() if t.startswith('model name')),'runtime host')
    check(all(version(n)==v for n,v in r['packages'].items()) and build==r['numpy_build'],'numerical runtime')
    check(all(os.environ.get(n)==v=='2' for n,v in r['env'].items()) and all(os.environ.get(n)=='1' for n in ['TRANSFORMERS_OFFLINE','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE']) and os.environ.get('CUDA_VISIBLE_DEVICES')=='','offline CPU')
    return dict(pr27_modules=len(source),runtime_commitment=c.digest(r),packages_matched=len(r['packages']),helper_count=len(s['execution_helpers']),numpy_build_matched=True,
                thread_environment=2,pristine_reference_count=len(s['initial']),pristine_reference_commitment=c.digest(s['initial']),live_tensor_initialization=False,live_torch_build_check=False)


def ram():
    p=Path('/sys/fs/cgroup');r=dict(t.split() for t in (p/'memory.stat').read_text().splitlines());n=int((p/'memory.max').read_text());base=int(r['anon'])+int(r['kernel'])
    check(n==4294967296 and base<2*1024**3,'memory admission');return dict(limit=n,anon_plus_kernel=base)


def build(a):
    target=a.output;check(target.parent.is_dir() and not target.exists() and not target.is_symlink() and target.absolute()==target.resolve(),'fresh output')
    for p in [ROOT,a.cache,a.execution,a.pr27,a.student,a.pilot,a.replication,a.lexical,a.structure,a.reader]:check(p.resolve() not in target.parents,'source overlap')
    pin(ROOT/'DESIGN.md',c.PLAN);check(shutil.disk_usage(target.parent).free>=1010000000,'preflight floor');memory=ram();tic=time.monotonic();cpu=time.process_time()
    refs=c.parents(a.student,a.pilot,a.replication,a.lexical,a.structure);student,_,_,_,graph,timing=refs;host=metadata(a,student)
    for name,v in c.HELPERS.items():pin((a.reader if name in ('anchors.py','cohorts.py') else a.structure)/name,v)
    sys.path.insert(0,str(a.structure.resolve()));import census
    co,cc=census.dependencies(a.reader,a.pilot/'nested-student/components.py');roots,words,_,_=co.contents(a.cache);rows=roots+words
    check(len(roots)==ROOTS and len(rows)==len(set(rows))==TOTAL,'content only')
    arcs,bags=cc.relations(rows);links=arcs|bags;parts=sorted(cc.groups(TOTAL,links));gt=census.g;which=gt.assign(parts,ROOTS,TOTAL)
    check(len(parts)==19102 and len(arcs)==182648 and len(bags)==28 and which==census.independent_order(parts,ROOTS,TOTAL),'whole allocation')
    split=gt.split_summary(which,parts,ROOTS,arcs,bags);check(split==graph['proposed'] and split['crossing_components']==split['crossing_edges']==0,'PR72 split')
    represented=[p for p in parts if min(p)<ROOTS];root_groups={i:j for j,p in enumerate(represented) for i in p if i<ROOTS};sizes=Counter(root_groups.values())
    check(len(root_groups)==ROOTS and len(sizes)==5213 and max(sizes.values())==436 and list(sizes.values()).count(436)==1,'analysis group plan')
    blocks={};print('Verified full graph, parent commitments and both outer assignment implementations.',flush=True)
    for k in FOLDS:
        v=cut(rows,parts,links,which,k,split,cc);blocks[str(k)]=v;print('Block',k,'outer identities, inner component allocation, exclusions and eight planned passes verified.',flush=True)
    check('torch' not in sys.modules,'model runtime imported');space=c.disk(shutil.disk_usage(target.parent).free);memory['operator_peak_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    evidence=dict(plan=c.PLAN,parents=c.PINS,helpers=c.HELPERS,sources={n:sha(ROOT/n) for n in c.SOURCE},scope='content-only preflight',configuration=c.blueprint(),blocks=blocks,
        group_order=tag([root_groups[i] for i in range(ROOTS)]),memory=memory,storage=space,timing=c.timing(timing),runtime=host,training_authorized_by_preflight=False,
        reference_arrays_opened=False,predictions_opened=False,models_constructed=0,teacher_fits=0,student_fits=0,scoring_calls=0,wall_s=time.monotonic()-tic,cpu_s=time.process_time()-cpu)
    with target.open('x') as f:json.dump(evidence,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    print('Preflight',sha(target),'disk ready:',space['enough_for_staging'],'no execution permission granted')

if __name__=='__main__':
    u=argparse.ArgumentParser()
    for n in (*c.PINS,'reader','cache','pr27','execution','output'):u.add_argument('--'+n,required=True,type=Path)
    a=u.parse_args()
    with (a.output.parent/'.grouped-preflight.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);build(a)

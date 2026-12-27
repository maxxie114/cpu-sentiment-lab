"""Operator only: clean training content and prior structural commitments. No model imports."""
import argparse,hashlib,heapq,importlib.util,json,os,shutil,sys,resource,time
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import graph_tools as g
from graph_tools import need
from verify_structure import ROOT,PLAN,ROSTER,MEMBERS,TOOLS,HELPER,ANCHORS,check_records,load,sha,public_inputs


def dependencies(previous,component_file):
    # Do not execute any historical experiment entry point. Pin the three helper sources first.
    for filename,expected in [(previous/'anchors.py',ANCHORS),(previous/'cohorts.py',HELPER),(component_file,TOOLS)]:
        need(sha(filename)==expected,'source pin: '+filename.name)
    def module(file,name):
        need(name not in sys.modules,'unexpected cached import')
        spec=importlib.util.spec_from_file_location(name,file);part=importlib.util.module_from_spec(spec);sys.modules[name]=part;spec.loader.exec_module(part);return part
    module(previous/'anchors.py','anchors');co=module(previous/'cohorts.py','prior_census');cc=module(component_file,'prior_components')
    return co,cc


def sparse_parts(n,edges):
    if edges:
        a,b=map(np.asarray,zip(*edges));graph=csr_matrix((np.ones(len(a),dtype='i1'),(a,b)),shape=(n,n))
    else:graph=csr_matrix((n,n),dtype='i1')
    count,labels=connected_components(graph,directed=False);blocks=[[] for _ in range(count)]
    for i,j in enumerate(labels):blocks[j].append(i)
    return sorted(blocks)


def independent_order(parts,nroot,n,k=5):
    # Independent serialization + streaming priority queues, no reuse of assign().
    groups=[]
    for part in parts:
        p=np.sort(np.asarray(part,dtype='<i4'));roots=int(np.count_nonzero(p<nroot));code=hashlib.sha256(b'whole-component-v1:'+p.tobytes()).hexdigest()
        groups.append((roots,len(p),code,int(p[0]),p))
    groups.sort(key=lambda v:(-v[0],-v[1],v[2],v[3]));out=np.full(n,-1,dtype='i4');heap=[(0,0,j) for j in range(k)];changed=False
    for roots,size,_,_,p in groups:
        if not roots and not changed:
            heap=[(t,r,i) for r,t,i in heap];heapq.heapify(heap);changed=True
        first,second,lane=heapq.heappop(heap);out[p]=lane
        heapq.heappush(heap,(first+size,second,lane) if changed else (first+roots,second+size,lane))
    need(np.all(out>=0),'second assignment');return out.tolist()


def complete(rows,cc):
    n=len(rows);need(n==len(set(rows)),'duplicate vertex')
    spans,star=cc.relations(rows);other,alt=cc.check_edges(rows);need(spans==other and star==alt,'trie and slice agreement');del other,alt
    bag_groups,compressed,all_bags=g.build_bags(rows);need(star==compressed,'bag star equivalence')
    need(all(len(rows[i])<len(rows[j]) and len(rows[i])>=4 for i,j in spans),'direction')
    need(all(Counter(rows[i])==Counter(rows[j]) for i,j in all_bags) and not (spans&all_bags),'multisets')
    original=sorted(cc.groups(n,spans|star));adj=g.adjacent(n,spans|all_bags);independent=sparse_parts(n,spans|all_bags)
    need(original==independent==g.partitions(adj,range(n)),'component checks');g.inventory(original,n)
    return spans,all_bags,bag_groups,adj,original


def induced(fit,adj,spans,bag_groups,cc):
    # Restrict the multiset classes first, then build stars; do not just delete a star center.
    incidence=[sorted(fit.intersection(group)) for group in bag_groups];star={(v[0],i) for v in incidence for i in v[1:]};arcs={(i,j) for i,j in spans if i in fit and j in fit};refs=sorted(fit);sub={t:i for i,t in enumerate(refs)}
    contracted={(sub[i],sub[j]) for i,j in arcs|star};parts=g.partitions(adj,fit)
    checked=sorted([[refs[j] for j in p] for p in cc.groups(len(refs),contracted)])
    need(checked==parts,'fit adjacency');return dict(**g.describe(parts),contained_pairs=len(arcs),bag_links=len(star))


def prior_fold(k,roots,nonroots,folds,parts,spans,bags,bag_groups,adj,co,cc,roster,record):
    nroot=len(roots);ix=[i for i,j in enumerate(folds) if j==k];query=set(ix);n=nroot+len(nonroots)
    x={i for i,j in spans if j in query and i>=nroot};back={i+nroot for i in co.purge([roots[z] for z in ix],nonroots)};need(x==back,'one-way purge')
    fit=set(range(n))-query-x;key=g.tag(sorted(fit));order=g.tag(ix)
    need(key==roster['fit_hash']==record['fit_hash'] and order==roster['query_hash']==record['query_hash'],'exact memberships')
    need(record['queries']==roster['queries']==len(ix) and record['fit']==roster['fit']==len(fit) and record['additional_exclusions']==roster['extra_drops'],'roster counts')
    summary=induced(fit,adj,spans,bag_groups,cc);need(all(roster['inner'][z]==t for z,t in summary.items()),'PR66 fit graph')
    stats=g.classify(nroot,parts,spans,bags,adj,query,x,fit)
    return dict(fold=k,queries=len(query),purged_nonroots=len(x),fit=len(fit),query_hash=order,fit_hash=key,induced=summary,**stats)


def main(a):
    tic=time.monotonic();cpu=time.process_time();need(not a.output.exists() and shutil.disk_usage(a.output.parent).free>=1010000000,'new output and reserve')
    for d in (ROOT,a.cache,a.previous,a.rosters.parent,a.components.parent):need(d.resolve() not in a.output.resolve().parents,'separate output')
    need(sha(ROOT/'PLAN.md')==PLAN,'plan pin');rosters,prev=public_inputs(a.rosters,a.previous/'membership.json',a.components)
    co,cc=dependencies(a.previous,a.components);roots,nonroots,folds,_=co.contents(a.cache);nr=len(roots);rows=roots+nonroots;n=len(rows)
    need(nr==6047 and n==66210 and len(set(rows))==n,'training content only')
    spans,bags,bag_groups,adj,parts=complete(rows,cc)
    graph=dict(**g.describe(parts),roots=nr,nonroots=n-nr,contained_pairs=len(spans),bag_classes=len(bag_groups),bag_star_edges=sum(len(v)-1 for v in bag_groups),bag_clique_edges=len(bags),edges=len(spans)+len(bags))
    profiles={'all':g.profile(parts,nr,folds,range(5)),'replication':g.profile(parts,nr,folds,range(1,5))}
    print('Verified two edge enumerations and three full component partitions.',flush=True)
    history={}
    for k in range(1,5):
        history[str(k)]=prior_fold(k,roots,nonroots,folds,parts,spans,bags,bag_groups,adj,co,cc,rosters[k-1],prev[str(k)]['roster'])
        print('Reproduced fold',k,'query order, fit set, induced graph and direct/path checks.',flush=True)
    dest=g.assign(parts,nr,n);other=independent_order(parts,nr,n)
    need(dest==other,'partition order');new=g.split_summary(dest,parts,nr,spans,bags);need(new['assignment']==co.commit(other),'partition digest')
    need(sum(sum(1 for i in range(nr) if other[i]==j) for j in range(5))==nr,'queries once')
    result=dict(name='whole_component_audit_v1',plan=PLAN,rosters=ROSTER,membership=MEMBERS,component_source=TOOLS,
        source={k:sha(ROOT/k) for k in ('census.py','graph_tools.py','test_operator.py')},graph=graph,profiles=profiles,history=history,proposed=new,
        scope='Training structure only: no labels, scores, fitting, inference or validation.',
        cost=dict(wall_s=time.monotonic()-tic,cpu_s=time.process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    check_records(result,rosters,prev)
    with a.output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    print('Structural evidence',sha(a.output));print('Structural feasibility',new['structurally_feasible'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for opt in ('cache','previous','rosters','components','output'):parser.add_argument('--'+opt,type=Path,required=True)
    main(parser.parse_args())

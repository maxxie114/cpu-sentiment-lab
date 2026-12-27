"""All roots and their components retain their old block; add only rootless inputs."""
from pathlib import Path
import os,io,sys,zipfile
from collections import deque
import numpy as np,scipy
import verify_design as d,check_plan as cfg,grouped as g,linear as lin
from verify_design import need,pin,sha,load,write,ROOTS,ROWS,FIT,HERE,BLOCKS,OLD

def derive(parts,links,lanes,nroot):
    n=len(lanes);need(sorted(x for part in parts for x in part)==list(range(n)) and all(parts),'vertices')
    groups=sorted([sorted(p) for p in parts]);need(all(len({lanes[i] for i in p})==1 for p in groups),'mixed component')
    with_root=[p for p in groups if p[0]<nroot];rootless={i for p in groups if p[0]>=nroot for i in p};marked=set(range(nroot));queue=deque(marked);neighbors=[[] for _ in lanes]
    for x,y in links:
        need(0<=x<n and 0<=y<n and x!=y and lanes[x]==lanes[y],'crossing edge');neighbors[x].append(y);neighbors[y].append(x)
    while queue:
        for v in neighbors[queue.popleft()]:
            if v not in marked:marked.add(v);queue.append(v)
    need(rootless==set(range(n))-marked,'root reachability')
    labels={i:j for j,p in enumerate(with_root) for i in p if i<nroot};return rootless,with_root,np.array([labels[i] for i in range(nroot)],dtype='i4')

def restore(lanes,nroot,k,rootless,with_root,links):
    lanes=np.asarray(lanes);fit,q=g.indices(lanes,nroot,k);add=sorted(i for i in rootless if lanes[i]==k);fresh=np.union1d(fit,np.asarray(add,dtype='i8'));keep=set(fresh.tolist());selected=set(q.tolist())
    forbidden={i for group in with_root if selected.intersection(group) for i in group}
    need(keep==set(range(len(lanes)))-forbidden and all(i>=nroot for i in add) and keep-set(fit)==set(add) and rootless<=keep,'exact complement')
    need(not any((x in keep)!=(y in keep) for x,y in links) and all(not (set(p)&keep and set(p)&forbidden) for p in with_root),'component separation')
    need(np.array_equal(fit[fit<nroot],fresh[fresh<nroot]) and not selected.intersection(keep),'unchanged roots')
    return fit,q,fresh,add

def prepare(a):
    pin(HERE/'PLAN.md',cfg.PLAN)
    for name,z in cfg.PREVIOUS.items():pin(HERE/name,z)
    parents=cfg.prior(a.grouped,a.structural,a.lexical,a.membership);baseline,_,_,refs=parents;graph,m=refs[:2]
    for name,z in d.TOOLS.items():
        path={'components.py':a.components,'span_probe.py':a.sparse/'span_probe.py','anchors.py':a.reader/'anchors.py','cohorts.py':a.reader/'cohorts.py'}.get(name,a.structural/name);pin(path,z)
    sys.path[:0]=[str(a.structural.resolve()),str(a.sparse.resolve())];import census,span_probe as reader
    co,cc=census.dependencies(a.reader,a.components);roots,words,old,origin=co.contents(a.cache);rows=roots+words;old=np.asarray(old)
    need(len(roots)==ROOTS and len(set(rows))==len(rows)==ROWS,'row inventory')
    spans,bags=cc.relations(rows);links=spans|bags;parts=sorted(cc.groups(ROWS,links));gt=census.g
    need(len(spans)==graph['graph']['contained_pairs'] and len(bags)==graph['graph']['bag_star_edges']==graph['graph']['bag_clique_edges'] and len(parts)==19102,'components')
    lanes=gt.assign(parts,ROOTS,ROWS);need(lanes==census.independent_order(parts,ROOTS,ROWS),'allocation order');split=gt.split_summary(lanes,parts,ROOTS,spans,bags);need(split==baseline['split']==graph['proposed'],'prior assignment')
    pool,with_root,labels=derive(parts,links,lanes,ROOTS);need(len(pool)==cfg.POOL and len(with_root)==cfg.GROUPS,'eligible counts');blocks={};jobs={};original={};seen=set()
    for k in BLOCKS:
        b=split['blocks'][k];fit,q,fresh,add=restore(lanes,ROOTS,int(k),pool,with_root,links)
        need(lin.bytes_hash(q)==b['query_hash'] and lin.bytes_hash(fit)==b['fit_hash'] and len(fit)==FIT and not seen.intersection(add),'previous exact membership')
        seen.update(add);jobs[k]=(fresh,q);original[k]=(fit,q)
        blocks[k]=dict(query_hash=lin.bytes_hash(q),baseline_hash=lin.bytes_hash(fit),fit_hash=lin.bytes_hash(fresh),addition_hash=lin.bytes_hash(add),queries=len(q),fit=len(fresh),fit_roots=int(np.count_nonzero(fresh<ROOTS)),added=len(add),held_with_roots=ROWS-len(fresh),eligible_in_fit=len(pool.intersection(fresh)))
    need(pool==seen,'additions exactly once');selected=[p for p in with_root if any(i<ROOTS and old[i]!=0 for i in p)];lookup={i:j for j,p in enumerate(selected) for i in p if i<ROOTS and old[i]!=0}
    matrix=np.asarray([(int(k),i,int(origin[i]),lookup[i]) for k in OLD for i in np.flatnonzero(old==int(k))],dtype='<i4');tmp=io.BytesIO();np.save(tmp,matrix,allow_pickle=False)
    need(d.digest(tmp.getvalue())==m['group_map'] and len(selected)==d.G and len(lookup)==d.N and max(np.bincount(matrix[:,3]))==368,'common groups')
    need(all(lin.bytes_hash(matrix[matrix[:,0]==int(k),1])==baseline['comparators'][k]['query_hash'] for k in OLD),'historical order')
    spec=dict(**cfg.constants(),blocks=blocks,rootless_components=len(parts)-len(with_root),rootless_rows=len(pool),root_components=len(with_root),max_roots=int(max(np.bincount(labels))),shared_components=0,crossing_edges=0,
              rootless_hash=lin.bytes_hash(sorted(pool)),common_map=d.digest(tmp.getvalue()),full_map=lin.bytes_hash(labels),source={n:sha(HERE/n) for n in cfg.CODE},runtime=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0]))
    cfg.validate(spec,parents)
    if a.stage=='lock':return spec
    need(a.pin and a.package and a.package_sha and pin(a.out/'protocol.json',a.pin).read_bytes()==d.encode(spec),'locked protocol')
    with zipfile.ZipFile(pin(a.package,a.package_sha)) as z:
        need(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==d.encode(spec) and all(z.read(n)==(HERE/n).read_bytes() for n in cfg.CODE),'public code')
    # The graph and inputs are fixed before opening the original reference array.
    r,y,f,w,b=reader.load(a.cache);need(r==roots and w==words and np.array_equal(f,old),'reader agreement')
    return spec,rows,np.r_[y,np.asarray(b,dtype='i8')],jobs,matrix,(parents,original,labels)

def parser():
    u=g.parser();u.add_argument('--grouped',required=True,type=Path);return u

def guard(a):
    for p in [a.grouped,getattr(a,'baseline',None),getattr(a,'archive',None)]:
        if p is not None:need(a.out!=p.resolve() and a.out not in p.resolve().parents and p.resolve() not in a.out.parents,'protected inputs')
    return g.isolate(a)
if __name__=='__main__':
    u=parser();u.add_argument('stage',choices=('lock','fit'));a=u.parse_args()
    with guard(a):
        need(not (a.out/'freeze.json').exists(),'frozen')
        if a.stage=='lock':write(a.out/'protocol.json',prepare(a));print('Locked',sha(a.out/'protocol.json'))
        else:g.train(a,prepare(a))

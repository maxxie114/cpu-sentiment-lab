"""Pure graph bookkeeping. Each vertex is a unique input, with root ordinals first."""
from collections import defaultdict,Counter,deque
from itertools import combinations
import hashlib,struct

SALT=b'whole-component-v1:'
KINDS=('direct','via_queries','removed_bridge','separate')
TYPES=('query_contains_root','query_contains_nonroot','root_contains_query','nonroot_contains_query','equal_bag_root','equal_bag_nonroot')

def need(cond,msg):
    if not cond:raise ValueError(msg)

def packed(ids):return struct.pack('<'+'i'*len(ids),*ids)
def tag(ids):return hashlib.sha256(packed(ids)).hexdigest()
def choose2(n):return n*(n-1)//2

def build_bags(rows):
    keys=defaultdict(list)
    for i,row in enumerate(rows):keys[tuple(sorted(row))].append(i)
    sets=[v for v in keys.values() if len(v)>1]
    return sets,{(v[0],j) for v in sets for j in v[1:]},set(pair for v in sets for pair in combinations(v,2))

def adjacent(n,edges):
    adj=[set() for _ in range(n)]
    for a,b in edges:
        need(0<=a<n and 0<=b<n and a!=b,'graph endpoints');adj[a].add(b);adj[b].add(a)
    return adj

def distances(adj,sources,banned):
    need(not sources.intersection(banned),'banned source');d=[-1]*len(adj);queue=deque(sources)
    for i in queue:d[i]=0
    while queue:
        i=queue.popleft()
        for j in adj[i]:
            if j not in banned and d[j]<0:d[j]=d[i]+1;queue.append(j)
    return d

def partitions(adj,allowed):
    # DFS without reliance on external component labels or a star center.
    remaining=set(allowed);groups=[]
    while remaining:
        x=remaining.pop();stack=[x];part=[]
        while stack:
            i=stack.pop();part.append(i)
            for j in adj[i]:
                if j in remaining:remaining.remove(j);stack.append(j)
        groups.append(sorted(part))
    return sorted(groups)

def inventory(parts,n):
    need(all(len(p)>0 for p in parts) and sorted(i for p in parts for i in p)==list(range(n)),'partition inventory')

def describe(parts):
    sizes=[len(p) for p in parts];return dict(rows=sum(sizes),distinct_components=len(sizes),largest=max(sizes),singletons=sizes.count(1))

def profile(parts,nroot,folds,eligible):
    selected=set(eligible);by_size=Counter();rootless=0;single_root_rows=0;cross_parts=cross_roots=same_pairs=cross_pairs=0
    sharing=Counter();seen=set();largest=0;largest_rows=0;rootless_rows=0
    for block in parts:
        rr=[i for i in block if i<nroot];roots=[i for i in rr if folds[i] in selected]
        if not roots:
            if not rr:rootless+=1;rootless_rows+=len(block)
            continue
        need(seen.isdisjoint(roots),'unique roots');seen.update(roots);k=len(roots);by_size[k]+=1
        if k==1:single_root_rows+=len(block)
        largest=max(largest,k);largest_rows=max(largest_rows,len(block));counts=Counter(folds[i] for i in roots)
        local=sum(choose2(a) for a in counts.values());same_pairs+=local;cross_pairs+=choose2(k)-local
        if len(counts)>1:cross_parts+=1;cross_roots+=k
        for freq in counts.values():
            category=('both' if freq>1 else 'other_only') if len(counts)>1 else ('same_only' if freq>1 else 'alone')
            sharing[category]+=freq
    need(seen=={i for i in range(nroot) if folds[i] in selected},'root universe')
    return dict(roots=len(seen),root_components=sum(by_size.values()),single_root_components=by_size[1],max_roots=largest,max_component_rows=largest_rows,
                multi_root_components=sum(z for k,z in by_size.items() if k>1),cross_components=cross_parts,cross_roots=cross_roots,
                within_pairs=same_pairs,between_pairs=cross_pairs,root_sharing={k:sharing[k] for k in ('alone','same_only','other_only','both')},
                components_by_root_count={str(k):v for k,v in sorted(by_size.items()) if v},rootless_components=rootless,rootless_rows=rootless_rows)

def classify(nroot,parts,spans,bags,adj,query,removed,fit):
    # Directed relations for direct evidence; undirected paths for connectivity.
    universe=set(range(len(adj)));need(bool(query and fit) and query|removed|fit==universe and len(query)+len(removed)+len(fit)==len(adj),'three-way roster')
    need(all(i<nroot for i in query) and all(i>=nroot for i in removed),'root roles')
    full=distances(adj,fit,set());kept=distances(adj,fit,removed);pools={k:set() for k in KINDS}
    for i in query:
        if kept[i]==1:k='direct'
        elif kept[i]>1:k='via_queries'
        elif full[i]>=0:k='removed_bridge'
        else:k='separate'
        pools[k].add(i)
    neighbors={kind:set() for kind in TYPES};retained=set();incident=set()
    def edge(u,v,kind):
        neighbors[kind].add((u,v));retained.add(v);incident.add(u)
    for small,large in spans:
        if small in query and large in fit:edge(small,large,'root_contains_query' if large<nroot else 'nonroot_contains_query')
        if large in query and small in fit:edge(large,small,'query_contains_root' if small<nroot else 'query_contains_nonroot')
    for x,y in bags:
        if y in query:x,y=y,x
        if x in query and y in fit:edge(x,y,'equal_bag_root' if y<nroot else 'equal_bag_nonroot')
    need(not neighbors['query_contains_nonroot'],'purge violation')
    need(incident==pools['direct']=={x for x in query if adj[x]&fit},'direct adjacency')
    # Second classification by independent induced partitions, not shortest paths.
    groups=partitions(adj,query|fit)
    touching={i for p in groups if any(j in fit for j in p) for i in p if i in query}
    shared={i for p in parts if any(j in fit for j in p) for i in p if i in query}
    need(touching-incident==pools['via_queries'] and shared-touching==pools['removed_bridge'] and query-shared==pools['separate'],'induced connectivity')
    twice={i for i in pools['removed_bridge'] if any(adj[x]&fit for x in adj[i]&removed)}
    need(twice=={i for i in pools['removed_bridge'] if full[i]==2},'two-edge witness')
    touches=[p for p in parts if any(i in query for i in p)];blocked={i for p in touches for i in p};extra=fit&blocked;reduced=fit-extra
    need(removed<=blocked and blocked==query|removed|extra and all(not (adj[i]&reduced) for i in blocked),'component holdout')
    need(extra=={i for i,d in enumerate(distances(adj,query,set())) if i in fit and d>=0},'retained row accounting')
    need(all(not (set(p)&reduced and set(p)&query) for p in parts),'residual group')
    er=sum(i<nroot for i in extra);full_bins=Counter(full[i] for i in shared)
    return dict(classification={k:len(v) for k,v in pools.items()},direct_edge_counts={k:len(v) for k,v in neighbors.items()},
                direct_edges=sum(map(len,neighbors.values())),distinct_fit_neighbors=len(retained),removed_two_edges=len(twice),
                full_distance_hist={str(k):v for k,v in sorted(full_bins.items())},touched_components=len(touches),shared_components=sum(any(i in fit for i in p) for p in touches),
                extra_drop_roots=er,extra_drop_nonroots=len(extra)-er,strict_fit=len(reduced),strict_fit_roots=sum(i<nroot for i in reduced),
                strict_fit_hash=tag(sorted(reduced)),strict_crossing_components=0)

def assign(parts,nroot,n,k=5):
    inventory(parts,n);need(1<k<=nroot<=n,'block count');rank=[]
    for p in parts:
        ids=sorted(p);a=sum(i<nroot for i in ids);rank.append((-a,-len(ids),hashlib.sha256(SALT+packed(ids)).digest(),ids[0],ids))
    sizes=[0]*k;roots=[0]*k;which=[-1]*n
    for minus,_,_,_,ids in sorted(rank):
        order=(lambda i:(roots[i],sizes[i],i)) if minus else (lambda i:(sizes[i],roots[i],i))
        target=min(range(k),key=order);roots[target]-=minus;sizes[target]+=len(ids)
        for i in ids:which[i]=target
    return which

def split_summary(which,parts,nroot,spans,bags,k=5):
    n=len(which);inventory(parts,n);need(set(which)<=set(range(k)),'group IDs');blocks={}
    crossed=sum(len({which[i] for i in p})>1 for p in parts)
    edge_cross=sum(which[i]!=which[j] for i,j in spans|bags)
    rootless={i for p in parts if min(p)>=nroot for i in p};count=Counter(which[min(p)] for p in parts)
    for lane in range(k):
        hold=[i for i,t in enumerate(which) if t==lane];fit=[i for i,t in enumerate(which) if t!=lane];q=[i for i in hold if i<nroot]
        blocks[str(lane)]=dict(rows=len(hold),components=count[lane],queries=len(q),fit=len(fit),fit_roots=nroot-len(q),
                              rootless_withheld=len(rootless.intersection(hold)),query_hash=tag(q),fit_hash=tag(fit))
    feasible=not crossed and not edge_cross and all(v['queries']>0 and v['fit']>0 and 20*abs(k*v['queries']-nroot)<=nroot and 20*abs(k*v['rows']-n)<=n for v in blocks.values())
    return dict(assignment=tag(which),blocks=blocks,crossing_components=crossed,crossing_edges=edge_cross,structurally_feasible=feasible)

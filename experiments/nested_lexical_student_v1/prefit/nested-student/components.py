"""Split an existing fit roster only. Uses no student, targets, labels or query text."""
from collections import Counter,defaultdict
import hashlib,struct
import numpy as np

def need(b,s):
    if not b:raise ValueError(s)

def h(x):return hashlib.sha256(x).hexdigest()
def code(x):return np.asarray(x,dtype='<i4').tobytes()
def digest(x):return h(code(x))

def relations(rows):
    idx={x:i for i,x in enumerate(rows) if len(x)>=4};edges=set();bags={};equivalent=set()
    for i,q in enumerate(rows):
        k=tuple(sorted(q));j=bags.setdefault(k,i)
        if i!=j:equivalent.add((j,i))
        for b in range(4,len(q)+1):
            for a in range(b-3):
                z=idx.get(q[a:b])
                if z is not None and z!=i:edges.add((z,i))
    return edges,equivalent

def check_edges(rows):
    trie={};bags=defaultdict(list);edges=set()
    for i,q in enumerate(rows):
        bags[tuple(sorted(Counter(q).items()))].append(i)
        if len(q)<4:continue
        node=trie
        for x in q:node=node.setdefault(x,{})
        node[None]=i
    for j,q in enumerate(rows):
        for a in range(len(q)-3):
            node=trie
            for x in q[a:]:
                if x not in node:break
                node=node[x]
                if None in node and node[None]!=j:edges.add((node[None],j))
    return edges,{(inds[0],i) for inds in bags.values() for i in inds[1:]}

def groups(n,edges):
    parent=list(range(n))
    def root(x):
        while x!=parent[x]:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for a,b in edges:
        x,y=root(a),root(b);parent[max(x,y)]=min(x,y)
    keys=defaultdict(list)
    for i in range(n):keys[root(i)].append(i)
    return list(keys.values())

def split(rows,k=5):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    n=len(rows);need(2<=k<=n and len(set(rows))==n and all(len(w) and min(w)>=104 and max(w)<30522 for w in rows),'row identity')
    spans,bags=relations(rows);need((spans,bags)==check_edges(rows),'span reconstruction');edges=spans|bags;parts=groups(n,edges);need(len(parts)>=k,'insufficient groups');tag=lambda a:(-len(a),hashlib.sha256(b'nested-fit-v1:'+code(a)).digest(),a[0]);parts.sort(key=tag)
    graph=csr_matrix((np.ones(len(edges),dtype='i1'),([i for i,j in edges],[j for i,j in edges])),shape=(n,n));num,labels=connected_components(graph,directed=False)
    need(num==len(parts) and all(len(set(labels[ix]))==1 for ix in parts) and len({int(labels[ix[0]]) for ix in parts})==len(parts),'independent components')
    sizes=[0]*k;f=np.full(n,-1,dtype='i8')
    for ix in parts:
        t=min(range(k),key=lambda j:(sizes[j],j));sizes[t]+=len(ix);f[ix]=t
    need(all(f[i]==f[j] for i,j in edges) and np.bincount(f).tolist()==sizes and min(sizes)>0,'no crossing')
    return f,dict(rows=n,distinct_components=len(parts),largest=max(map(len,parts)),singletons=sum(len(x)==1 for x in parts),contained_pairs=len(spans),bag_links=len(bags),sizes=sizes,assignment=digest(f),folds=[dict(fold=j,fit_hash=digest(np.flatnonzero(f!=j)),query_hash=digest(np.flatnonzero(f==j)),fit=n-sizes[j],query=sizes[j]) for j in range(k)])

def rotate(rows,isroot,y,folds):
    n=len(rows);need(n==len(y)==len(folds)==len(isroot) and set(y)=={0,1} and all(type(k) is bool for k in isroot),'strata')
    pools=defaultdict(list)
    for i,(w,v,k,z) in enumerate(zip(rows,isroot,folds,y)):pools[int(k),v,int(z),len(w)].append(i)
    order=np.arange(n,dtype='i8');rank=lambda i:(h(b'nested-control-v1:'+code(rows[i])),i)
    for group in pools.values():
        ix=sorted(group,key=rank);half=len(ix)//2;order[ix]=ix[half:]+ix[:half]
    need(sorted(order.tolist())==list(range(n)) and all((int(folds[i]),isroot[i],y[i],len(rows[i]))==(int(folds[j]),isroot[j],y[j],len(rows[j])) for i,j in enumerate(order)),'strata rotation')
    return order,dict(groups=len(pools),movable=sum(len(ix) for ix in pools.values() if len(ix)>1),singleton_groups=sum(len(ix)==1 for ix in pools.values()),rotation=digest(order))

"""Construct loss weights only from inputs and labels actually in the fit roster."""
from collections import Counter,defaultdict
import math,hashlib,struct
import numpy as np

def require(v,reason):
    if not v:raise ValueError(reason)

def code(x):return np.asarray(x,dtype='<i4').tobytes()
def h(b):return hashlib.sha256(b).hexdigest()
def weight_hash(a):return h(np.asarray(a,dtype='<f4').tobytes())

def contain(tokens,is_root):
    table={tuple(w):i for i,(w,r) in enumerate(zip(tokens,is_root)) if not r and len(w)>=4};links=defaultdict(set)
    for i,(w,r) in enumerate(zip(tokens,is_root)):
        if not r:continue
        for begin in range(len(w)-3):
            for end in range(begin+4,len(w)+1):
                j=table.get(w[begin:end]);
                if j is not None:links[j].add(i)
    return links

def trie_links(tokens,is_root):
    head={};result=set()
    for i,w in enumerate(tokens):
        if is_root[i] or len(w)<4:continue
        t=head
        for piece in w:t=t.setdefault(piece,{})
        t[-1]=i
    for i,w in enumerate(tokens):
        if not is_root[i]:continue
        for start in range(len(w)):
            t=head
            for piece in w[start:]:
                if piece not in t:break
                t=t[piece]
                if -1 in t:result.add((t[-1],i))
    return result

def cv(x):
    if not x:return 0.
    mean=math.fsum(x)/len(x);return math.sqrt(math.fsum((z-mean)**2 for z in x)/len(x))/mean

def construct(tokens,is_root,labels):
    n=len(tokens);require(n==len(labels)==len(is_root) and all(type(r) is bool for r in is_root) and set(labels)<={0,1},'fit columns')
    require(len(set(tokens))==n and all(w and min(w)>0 for w in tokens),'duplicate or empty')
    raw=contain(tokens,is_root);second=trie_links(tokens,is_root);require(second=={(a,b) for a,vals in raw.items() for b in vals},'containment')
    parent={j:next(iter(v)) for j,v in raw.items() if len(v)==1};sizes=Counter(parent.values());buckets=defaultdict(list)
    for j in parent:buckets[(len(tokens[j]),labels[j])].append(j)
    w=np.ones(n,dtype='<f4');sham=w.copy()
    for ids in buckets.values():
        rank=lambda j:(hashlib.sha256(b'family-weight-v1:'+code(tokens[j])).digest(),tokens[j]);ids=sorted(ids,key=rank);weights=[1/math.sqrt(sizes[parent[j]]) for j in ids];m=math.fsum(weights)/len(ids)
        w[ids]=[v/m for v in weights];half=len(ids)//2;sham[ids]=w[ids[half:]+ids[:half]]
    # Independent reconstruction by sorted edges and explicit byte packing.
    degrees=Counter(j for j,r in second);keys={};profile=defaultdict(int);back=defaultdict(list)
    for j,i in sorted(second):
        if degrees[j]==1:keys[j]=i;profile[i]+=1
    for j,i in keys.items():
        rank=hashlib.sha256(b'family-weight-v1:'+struct.pack('<'+'i'*len(tokens[j]),*tokens[j])).hexdigest()
        back[labels[j],len(tokens[j])].append((rank,tokens[j],j))
    require(keys==parent and profile==sizes,'families');error=0.
    for group in back.values():
        u=[row[2] for row in sorted(group)];unscaled=np.array([profile[keys[j]] for j in u],dtype='f8')**(-.5);expected=np.array(unscaled/unscaled.mean(),dtype='<f4')
        require(np.array_equal(w[u],expected) and np.array_equal(sham[u],np.roll(expected,-(len(u)//2))),'reconstruction')
        require(sorted(w[u])==sorted(sham[u]),'stratum histogram');error=max(error,abs(math.fsum(w[u])/len(u)-1))
    rest=sorted(set(range(n))-set(keys));require(np.array_equal(w[rest],sham[rest]) and np.all(w[rest]==1.) and error<=1e-6,'ineligible rows')
    mass=lambda v:[math.fsum(v[j] for j in js) for js in members.values()]
    members=defaultdict(list)
    for j,i in parent.items():members[i].append(j)
    stats=dict(n=n,roots=sum(is_root),short=sum(1 for w0,r in zip(tokens,is_root) if not r and len(w0)<4),multi=sum(len(z)>1 for z in raw.values()),eligible=len(keys),unlinked_long=sum(1 for j in rest if not is_root[j] and len(tokens[j])>=4 and j not in raw),
        families=len(sizes),max_family=max(sizes.values(),default=0),strata=len(back),unequal_slots=int(np.count_nonzero(w!=sham)),weight_min=float(w.min()),weight_max=float(w.max()),largest_mean_error=error,
        mass_cv=dict(uniform=cv(list(sizes.values())),family=cv(mass(w)),rotated=cv(mass(sham))),
        digests=dict(family=weight_hash(w),rotated=weight_hash(sham)),edge_hash=h(code(sorted(second))))
    require(stats['roots']+stats['short']+stats['multi']+stats['eligible']+stats['unlinked_long']==n,'partition')
    return {'family':w,'rotated':sham},stats

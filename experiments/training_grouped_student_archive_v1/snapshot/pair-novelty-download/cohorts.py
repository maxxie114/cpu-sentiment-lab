"""Outcome-blind roster and pair census. No response file or gold array is read here."""
from collections import defaultdict,Counter
from fractions import Fraction
import argparse,hashlib,os,struct,shutil
from pathlib import Path
import numpy as np
from anchors import ROOT,ASSIGN,FOLDS,MANIFEST,PRIOR,PINS,VIEWS,enc,need,h,load,pin,chain,link

PLAN='1cf387c9d4631dd4d60815ae44491e946216c3e9de4df6f57211ef46a4689a16'
HELPER='5592050c3e590299916ac89121566379fb2d2d6f060bf913e4b68f655a517892'
V=30522;HALVES=('higher','lower');SETS=('full','balanced');N_HIGH={'1':622,'2':602,'3':605,'4':607}

def digest(x):return hashlib.sha256(x).hexdigest()
def packed(values):return np.ascontiguousarray(values,dtype='<i4').tobytes()
def commit(indices):return digest(packed(indices))
def write(path,z):
    with path.open('xb') as f:f.write(enc(z));f.flush();os.fsync(f.fileno())

def contents(cache):
    base=cache/'base';mr=load(cache/'manifest.json',MANIFEST);ids=load(base/'record.json',mr['base'])['arrays']
    def index(k):
        need(k in ('root_ix','tokens','lengths'),'content arrays only')
        return np.load(pin(base/(k+'.npy'),ids[k]),mmap_mode='r',allow_pickle=False)
    roots=index('root_ix');tokens=index('tokens')[:66215];sizes=index('lengths')[:66215]
    need(len(set(roots.tolist()))==len(roots)==6047 and len(tokens)==len(sizes)==66215 and 0<=min(roots)<=max(roots)<66215,'training index')
    need(np.all(tokens[:,0]==101) and 3<=min(sizes)<=max(sizes)<=64 and np.all(tokens[np.arange(len(sizes)),sizes-1]==102),'special tokens')
    rows=[tuple(t[1:int(n)-1].tolist()) for t,n in zip(tokens,sizes)]
    need(all(104<=min(z)<=max(z)<V for z in rows),'content IDs')
    keep=set(roots.tolist());r=[rows[i] for i in roots];w=list(dict.fromkeys(x for i,x in enumerate(rows) if i not in keep))
    need(len(set(r))==6047 and len(w)==60163 and set(r).isdisjoint(w),'unique inputs')
    fold=[int.from_bytes(hashlib.sha256(b'lexical-readout-v1:'+packed(sorted(x))).digest()[:8],'big')%5 for x in r]
    need(digest(bytes(fold))==ASSIGN,'prior outer index');return r,w,fold,roots


def purge(queries,phrases):
    index={t:i for i,t in enumerate(phrases) if len(t)>=4};dropped=set();trie={}
    for row,i in index.items():
        node=trie
        for x in row:node=node.setdefault(x,{})
        node[None]=i
    checkdrop=set()
    for q in queries:
        for i in range(len(q)-3):
            dropped.update(index[q[i:j]] for j in range(i+4,len(q)+1) if q[i:j] in index)
            node=trie
            for x in q[i:]:
                if x not in node:break
                node=node[x]
                if None in node:checkdrop.add(node[None])
    need(dropped==checkdrop,'independent span census');return dropped


def code_pairs(row):return [(u+1)*V+v for u,v in zip(row,row[1:])]

def dictionaries(fitrows):
    # Independently encode the vectorized feature dictionary and a set of actual tuples.
    words={t for row in fitrows for t in row};pairs={(t,u) for row in fitrows for t,u in zip(row,row[1:])}
    length=np.asarray(list(map(len,fitrows)),dtype='i8');flat=np.fromiter((x for r in fitrows for x in r),dtype='i8');need(length.min()>0 and len(flat)==length.sum(),'positions')
    interior=np.ones(len(flat),dtype=bool);interior[length.cumsum()-1]=False
    a=(flat[:-1]+1)*V+flat[1:];features=np.unique(np.r_[flat,a[interior[:-1]]])
    independent=sorted(words)+sorted((u+1)*V+v for u,v in pairs)
    need(np.array_equal(features,independent),'pair dictionary or boundary');return words,pairs,features


def stats_for_queries(queries,words,pairs,features):
    features=set(features.tolist());unknown=empty=0;obs=[]
    for q in queries:
        edges=list(zip(q,q[1:]));miss=sum(t not in pairs for t in edges);single=sum(x not in words for x in q)
        codes=code_pairs(q);need(miss==sum(x not in features for x in codes) and single==sum(x not in features for x in q),'position count')
        binary=set(codes)|set(q);unknown+=len(binary-features);empty+=int(binary.isdisjoint(features))
        # Fractions are exact so median ties are not floating-point accidents.
        obs.append((len(q),single,miss,Fraction(miss,max(1,len(q)-1))))
    return obs,unknown,empty


def group(k,ix,queries,rows):
    n=len(rows);need(n==len(queries)==len(ix) and len(set(ix))==n,'indices');half=(n+int(k)%2)//2
    def key(i,prefix):return (digest(prefix+packed(queries[i])),ix[i])
    order=sorted(range(n),key=lambda i:(-rows[i][3],key(i,b'pair-novelty-v1:')))
    chosen={'higher':sorted(order[:half]),'lower':sorted(order[half:])};line=rows[order[half-1]][3];below=rows[order[half]][3]
    tie=dict(last_higher=str(line),first_lower=str(below),higher_at_edge=sum(rows[i][3]==line for i in chosen['higher']),lower_at_edge=sum(rows[i][3]==line for i in chosen['lower']))
    g=defaultdict(lambda:defaultdict(list));balanced={k:[] for k in HALVES}
    for side,items in chosen.items():
        for i in items:
            size,single,_,_=rows[i]
            if single==0 and size>1:g[size][side].append(i)
    for size,d in g.items():
        keep=min(len(d[x]) for x in HALVES)
        for side in HALVES:balanced[side]+=sorted(d[side],key=lambda i:key(i,b'pair-balance-v1:'))[:keep]
    for side in HALVES:balanced[side].sort()
    # Second check: dense integer rank comparison and a separate group-by-length pass.
    def binaryhash(i,salt):
        b=struct.pack('<'+'i'*len(queries[i]),*queries[i]);return (hashlib.sha256(salt+b).digest(),ix[i])
    hashes=[binaryhash(i,b'pair-novelty-v1:') for i in range(n)]
    def precedes(i,j):
        a=rows[i][2]*max(1,rows[j][0]-1);b=rows[j][2]*max(1,rows[i][0]-1)
        return a>b or (a==b and hashes[i]<hashes[j])
    need(all(precedes(i,j) for i,j in zip(order,order[1:])),'fraction order')
    confirm={s:[] for s in HALVES}
    for length in sorted(set(q[0] for q in rows)-{1}):
        a,b=[sorted([i for i in chosen[s] if rows[i][:2]==(length,0)],key=lambda i:binaryhash(i,b'pair-balance-v1:')) for s in HALVES]
        for i,j in zip(a,b):confirm['higher'].append(i);confirm['lower'].append(j)
    need(all(sorted(confirm[s])==balanced[s] for s in HALVES),'independent length balance')
    return dict(full=chosen,balanced=balanced),tie


def describe(rows,ids,ix):
    n=len(ids);need(n>0 and len(set(ids))==n,'nonempty unique subset');z=[rows[i] for i in ids];length=Counter(v[0] for v in z)
    return dict(n=n,member_hash=commit([ix[i] for i in ids]),tokens=sum(v[0] for v in z),pair_positions=sum(v[0]-1 for v in z),unseen_pairs=sum(v[2] for v in z),no_pair=length[1],
                mean_absent=sum(float(v[3]) for v in z)/n,unseen_unigram_roots=sum(v[1]>0 for v in z),unseen_unigram_positions=sum(v[1] for v in z),
                eligible=sum(v[0]>1 and v[1]==0 for v in z),length_profile=digest(enc(sorted(length.items()))))


def census(a):
    pin(ROOT/'PLAN.md',PLAN);pin(ROOT/'anchors.py',HELPER);sparse=load(a.sparse,PRIOR);lex=chain(a.lexical,'lexical',True);net=chain(a.students,'students',True);proof=link(lex,net)
    need(sparse['manifest']==MANIFEST and sparse['unique_nonroot']==60163,'sparse input');r,w,fold,origin=contents(a.cache);n=len(r);allrows=r+w;seen=set();out={};private={}
    for k in FOLDS:
        j=int(k);old=sparse['folds'][j];ref=proof[k];ix=[i for i,z in enumerate(fold) if z==j];queries=[r[i] for i in ix]
        need(len(ix)==ref['queries']==old['n_query'] and seen.isdisjoint(ix) and commit(ix)==ref['query_hash'],'query binding');seen.update(ix)
        ex=purge(queries,w);fit=[i for i,z in enumerate(fold) if z!=j]+[n+i for i in range(len(w)) if i not in ex]
        prior=old['methods']['purged'];need(len(fit)==ref['fit']==prior['n_fit'] and ref['fit_hash']==commit(fit)==prior['fit_hash'] and len(ex)==old['n_exposed']==prior['dropped'] and set(fit).isdisjoint(ix),'purged membership')
        words,pairs,features=dictionaries([allrows[i] for i in fit]);obs,unknown,empty=stats_for_queries(queries,words,pairs,features);stamp=commit(features)
        for view in VIEWS:
            frozen=lex['fr']['fits'][ref['fit_hash']][view]
            need(frozen['vocab']==stamp and frozen['width']==len(features) and empty==frozen['empty_queries'] and unknown==frozen['unknown_features'],'prior features')
        groups,tie=group(k,ix,queries,obs);need(len(groups['full']['higher'])==N_HIGH[k],'odd allocation')
        profiles={scope:{side:describe(obs,ids,ix) for side,ids in bins.items()} for scope,bins in groups.items()}
        need(profiles['balanced']['higher']['length_profile']==profiles['balanced']['lower']['length_profile'],'balanced lengths')
        out[k]=dict(roster=ref,vocabulary=stamp,words=len(words),pairs=len(pairs),unknown_binary=unknown,empty=empty,tie=tie,groups=profiles)
        private[k]=(ix,origin[ix],groups)
    need(seen=={i for i,t in enumerate(fold) if t!=0} and len(seen)==4872,'query coverage')
    return dict(plan=PLAN,source=h(ROOT/'cohorts.py'),lineage=PINS,sparse=PRIOR,folds=out),private,net


def parser():
    p=argparse.ArgumentParser()
    for k in ('cache','lexical','students','sparse','output'):p.add_argument('--'+k,type=Path,required=True)
    return p

def guard(a):
    need(not a.output.exists() and shutil.disk_usage(a.output.parent).free>1010000000,'new output and reserve')
    for d in (ROOT,a.cache,a.lexical,a.students,a.sparse.parent):need(d.resolve() not in a.output.resolve().parents,'separate output')

if __name__=='__main__':
    args=parser().parse_args();guard(args);record,_,_=census(args);write(args.output,record)
    for k,z in record['folds'].items():
        print('Fold',k,'unique training pairs',z['pairs'],'higher/lower roots',*[z['groups']['full'][v]['n'] for v in HALVES], 'balanced per side',z['groups']['balanced']['higher']['n'])
    print('Membership seal',h(args.output))

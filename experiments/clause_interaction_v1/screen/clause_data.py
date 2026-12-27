"""Strictly training-derived counterbalancing, with input-only overlap removal by rejection."""
import hashlib,json
from pathlib import Path
import numpy as np
from frozen_cache import check,digest,read,sha256,sequences
from cpu_sentiment.repr_model import read_tokenizer
from cpu_sentiment.kd_cache import ASSETS

MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
LOCK='a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'
FRAME={'.':1012,'!':999,'?':1029,',':1010,'but':2021,'although':2348,'however':2174,'yet':2664,':':1024,';':1025,'though':2295,'whereas':6168,'while':2096}
FORBID=set(FRAME.values())-{1010}
HOLD=284

def pin(f,h):
    check(f.is_file() and f.absolute()==f.resolve() and sha256(f)==h,'digest '+f.name);return f

def core(seq):
    check(len(seq)>2 and seq[0]==101 and seq[-1]==102 and all(type(x) is int and 104<=x<30522 for x in seq[1:-1]),'source sequence')
    c=seq[1:-2]
    return c if seq[-2] in (1012,999) and 5<=len(c)<=27 and not FORBID.intersection(c) else None

def stimuli(n,p):
    check(n!=p and 5<=len(n)==len(p)<=27 and all(type(i) is int and 104<=i<30522 and i not in FORBID for i in n+p),'pair')
    v=[[101]+x+[1010,w]+y+[1012,102] for w in (2021,2348) for x,y in ((n,p),(p,n))]
    check(all(len(s)==2*len(n)+5<=64 for s in v) and sorted(v[0])==sorted(v[1]) and sorted(v[2])==sorted(v[3]),'multiset')
    check(all(sum(i!=j for i,j in zip(v[k],v[k+2]))==1 for k in (0,1)),'connective');return v

def make_pairs(rows):
    groups={};seen=set()
    for i,seq,y in rows:
        check(type(i) is int and i not in seen and type(y) is int and y in (0,1),'identity');seen.add(i)
        t=core(seq)
        if t is not None:groups.setdefault(len(t),[[],[]])[y].append((digest(['clause-pair-v1',t]),i,t))
    pairs=[]
    for neg,pos in groups.values():
        for (_,i,n),(_,j,p) in zip(sorted(neg),sorted(pos)):
            pairs.append((digest(['clause-split-v1',n,p]),i,j,n,p))
    check(len({tuple(z) for _,i,j,n,p in pairs for z in (n,p)})==len(pairs)*2,'duplicate content')
    return sorted(pairs),sum(len(v) for bins in groups.values() for v in bins)

def guard(seq,blocked):
    keys=set(map(tuple,seq));check(len(keys)==len(seq),'duplicate generated input');check(not keys.intersection(blocked),'prior overlap')

def build(a):
    m=read(pin(a.cache/'manifest.json',MANIFEST));q=read(pin(a.cache/'lock.json',LOCK));check(m['lock']==LOCK and not q['original_test_opened'],'cache')
    base=a.cache/'base';rec=read(pin(base/'record.json',m['base']))
    def array(k):return np.load(pin(base/(k+'.npy'),rec['arrays'][k]),mmap_mode='r',allow_pickle=False)
    ix=array('root_ix');y=array('gold');tok=array('tokens');length=array('lengths');check(len(ix)==6047 and len(tok)==74749 and ix.min()>=0 and ix.max()<66215,'train roots')
    pairs,count=make_pairs((int(i),tok[i,:length[i]].tolist(),int(y[i])) for i in ix)
    check(len(pairs)==1417 and count==3094,'feasibility');source=[j for z in pairs for j in z[1:3]];check(len(set(source))==len(source),'source repeats')
    vocab=pin(a.teacher/'vocab.txt',ASSETS['vocab.txt']).read_text().splitlines();check(all(vocab[i]==s for s,i in FRAME.items()),'frame IDs')
    tok2=read_tokenizer(a.teacher);blocked=set(tuple(v[:l].tolist()) for v,l in zip(tok,length))
    for name in ('stsa.fine.train','stsa.fine.dev','stsa.binary.train','stsa.binary.dev'):
        f=pin(a.sst/name,q['inputs'][name]);texts=[line.split(maxsplit=1)[1] for line in f.read_text().splitlines()];blocked.update(map(tuple,sequences(tok2,texts)))
    all_inputs=[s for z in pairs for s in stimuli(z[3],z[4])];guard(all_inputs,blocked)
    train=all_inputs[4*HOLD:];receipt=dict(cache=MANIFEST,candidates=count,pairs=len(pairs),source_count=len(source),training_pairs=len(train)//4,reserved_pairs=HOLD,
         source_order=digest(source),training_digest=digest(train),reserved_digest=digest(all_inputs[:4*HOLD]),max_width=max(map(len,all_inputs)),min_width=min(map(len,all_inputs)),overlap=0,
         synthetic_labels=0,check_files={k:q['inputs'][k] for k in ('stsa.fine.train','stsa.fine.dev','stsa.binary.train','stsa.binary.dev')})
    return train,receipt

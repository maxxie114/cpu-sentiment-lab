"""Definitions shared by the offline verifier and private sparse training screen."""
import re,hashlib,math,struct
from collections import defaultdict

PLAN='11a246c0171a9a1ffe7bab80ce5ba1dc58aced80e9d39c21a281fedced9f6bd4'
PRIOR='0473f604b89b8972b08ddff0a65a468be4aefcdd027ef8e3f7f077d6062741fe'
CODE='67414c962d04e527b5f75ac0a6f37e7d68ff82769a9533360741826b6ba3a6d6'
VOCAB='07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
NAMES=('real','rotated')

def need(x,msg):
    if not x:raise ValueError(msg)

def grams(s):
    if not re.fullmatch(r'(?:##)?[a-z]{3,}',s):return ()
    x='<'+s.removeprefix('##')+'>';return tuple(sorted({x[i:i+3] for i in range(len(x)-2)}))

def order(i):return (hashlib.sha256(b'spelling-screen-v1:'+struct.pack('<i',i)).digest(),i)

def mapping(vocab):
    bags=[grams(w) if i>=104 else () for i,w in enumerate(vocab)];groups=defaultdict(list);perm=list(range(len(vocab)))
    for i,(w,z) in enumerate(zip(vocab,bags)):
        if z:groups[w.startswith('##'),len(w.removeprefix('##')),len(z)].append(i)
    single=0
    for ids in groups.values():
        ids.sort(key=order);n=len(ids);single+=int(n==1)
        for j,i in enumerate(ids):perm[i]=ids[(j+n//2)%n]
    return bags,perm,len(groups),single

def gate(summary,old,folds):
    a,b=[summary[k] for k in NAMES];return dict(vs_rotation=a['correct']-b['correct']>=31,vs_counts=a['correct']-old['correct']>=31,
        mse_both=a['mse']<min(b['mse'],old['mse']),four_folds=sum(x['real']['correct']>x['rotated']['correct'] for x in folds)>=4)

"""Post-hoc training-cache audit. NumPy needed only to read the private clean arrays."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import groupby
import argparse, hashlib, json, math, struct

HERE=Path(__file__).resolve().parent
DESIGN='50283c6a7398daaad016c4e415bc9e6c6207efd49a1c81e18e9dbf6984c7e380'
PROTOCOL='4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f'
AUDIT='cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab'
STRATA='bc3f773ef6d7a15b2aedba1036f0a2d32743f208bc03091dfdb53d973da64c5e'
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
REPORT='fcf2f4ca03cfd026f4ed5b2931efd89bf91a6e7aa2807530348f07ddc65ad38b'
BANDS=('none','below_half','half_to_90','at_least_90');MIN=30;SEEDS=(601,607);ROLES=('matched_block','placebo');SIGNS=('same','opposite')

def need(b,s):
    if not b:raise ValueError(s)

def filehash(p):
    need(p.absolute()==p.resolve() and p.is_file(),'non-canonical file');m=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(131072),b''):m.update(b)
    return m.hexdigest()

def pin(p,x):need(filehash(p)==x,'input digest: '+p.name);return p

def read(p,x):return json.loads(pin(p,x).read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
def pack(w):return struct.pack('<%di'%len(w),*w)
def fold(w):return int(sha(b'lexical-readout-v1:'+pack(sorted(w)))[:16],16)%5

def data(d):
    import numpy as np
    m=read(d/'manifest.json',MANIFEST);b=d/'base';a=read(b/'record.json',m['base'])['arrays']
    def load(k):return np.load(pin(b/(k+'.npy'),a[k]),allow_pickle=False,mmap_mode='r')
    n=66215;idx=load('root_ix').tolist();keep=set(idx);tokens=load('tokens')[:n];lengths=load('lengths')[:n];gold=load('gold').tolist()
    need(len(idx)==len(keep)==6047 and min(idx)>=0 and max(idx)<n and len(gold)==len(tokens)==len(lengths)==n and set(gold)=={0,1},'inventory')
    need(tokens.shape==(n,64) and np.all((lengths>=3)&(lengths<=64)) and np.all(tokens[:,0]==101) and np.all(tokens[np.arange(n),lengths-1]==102) and np.all(tokens[np.arange(64)>=lengths[:,None]]==0),'layout')
    rows=[tuple(t[1:int(k)-1].tolist()) for k,t in zip(lengths,tokens)]
    need(all(104<=min(w)<=max(w)<30522 for w in rows),'content IDs')
    roots=[rows[i] for i in idx];phrases={}
    for i,w in enumerate(rows):
        if i not in keep:need(phrases.setdefault(w,gold[i])==gold[i],'non-root conflict')
    need(len(set(roots))==6047 and len(phrases)==60163 and set(roots).isdisjoint(phrases),'deduplication')
    return roots,phrases,[gold[i] for i in idx]

def make_trie(words):
    trie={}
    for w in words:
        if len(w)>=4:
            node=trie
            for piece in w:node=node.setdefault(piece,{})
            node[None]=w
    return trie

def via_trie(q,trie):
    hits=set()
    for i in range(len(q)):
        node=trie
        for j in range(i,len(q)):
            if q[j] not in node:break
            node=node[q[j]]
            if None in node:hits.add(node[None])
    return hits

def via_slices(q,words):
    return {q[i:j] for j in range(4,len(q)+1) for i in range(j-3) if q[i:j] in words}

def exchange(words,exp):
    pools=defaultdict(lambda:[[],[]]);left=set();right=set()
    for w,y in words.items():
        if len(w)>=4:pools[len(w),y][int(w in exp)].append((sha(b'span-control-v1:'+pack(w)),w))
    for neg,pos in pools.values():
        for a,b in zip(sorted(pos),sorted(neg)):left.add(a[1]);right.add(b[1])
    need(left<=exp and not right&exp and Counter((len(w),words[w]) for w in left)==Counter((len(w),words[w]) for w in right),'paired balance')
    return left,right

def exchange_again(words,exp):
    def as_bytes(w):return b''.join(int(x).to_bytes(4,'little',signed=True) for x in w)
    def rank(w):return (len(w),words[w],hashlib.sha256(b'span-control-v1:'+as_bytes(w)).digest(),w)
    result=(set(),set());seq=sorted((w for w in words if len(w)>=4),key=rank)
    for key,g in groupby(seq,key=lambda w:(len(w),words[w])):
        a=[];b=[]
        for w in g:(a if w in exp else b).append(w)
        n=min(len(a),len(b));result[0].update(a[:n]);result[1].update(b[:n])
    return result

def band(m,n):
    need(0<=m<=n and n>0,'fraction')
    return BANDS[0 if not m else 1 if 2*m<n else 2 if 10*m<9*n else 3]

def choose(hits,exchanged):
    s=hits&exchanged
    if not s:return frozenset(),None
    m=max(map(len,s));tied=frozenset(x for x in s if len(x)==m)
    return tied,min(tied,key=lambda w:(sha(b'span-polarity-v1:'+pack(w)),w))

def backward(q,exchange_rows):
    for length in range(len(q),3,-1):
        t={q[i:i+length] for i in range(len(q)-length+1)}&exchange_rows
        if t:
            key=lambda w:hashlib.sha256(b'span-polarity-v1:'+b''.join(struct.pack('<i',z) for z in w)).digest()
            return t,sorted(sorted(t),key=key)[0]
    return set(),None

def assignments(s,roots,phrases):
    # Deliberately no query gold or model output argument.
    folds=[fold(w) for w in roots];trie=make_trie(phrases);all_tags=[];seen=set();checks=Counter()
    for k,f in enumerate(s['folds']):
        ix=[i for i,g in enumerate(folds) if g==k];need(f['fold']==k and sha(pack(ix))==f['query_indices'] and len(ix)==f['query_count'] and seen.isdisjoint(ix),'query IDs');seen.update(ix)
        hits=[via_slices(roots[i],phrases) for i in ix];tr=[via_trie(roots[i],trie) for i in ix];need(hits==tr and sum(map(bool,hits))==f['overlap_roots'],'trie membership')
        exp=set().union(*hits);a,b=exchange(phrases,exp);need((a,b)==exchange_again(phrases,set().union(*tr)) and len(a)==f['matched'],'two exchange sets');checks['matched']+=len(a);checks['unmatched']+=len(exp-a)
        for policy,drop in zip(ROLES,(a,b)):
            t=f['methods'][policy];fit=[i for i,g in enumerate(folds) if g!=k]+[len(roots)+i for i,w in enumerate(phrases) if w not in drop]
            need(len(fit)==t['n'] and sha(pack(fit))==t['fit_hash'] and len(exp-drop)==t['exposed_phrases_left'],'earlier fit sets');checks['fit_sets']+=1
        tags=[]
        for i,found in zip(ix,hits):
            q=roots[i];longest,one=choose(found,a);need((longest,one)==backward(q,a),'tied maximum');m=0 if one is None else len(one);key=band(m,len(q))
            check_key='none' if not m else 'below_half' if m/len(q)<.5 else 'half_to_90' if m/len(q)<.9 else 'at_least_90';need(key==check_key,'band')
            labels=frozenset(phrases[w] for w in longest);label=phrases[one] if one is not None else None
            tags.append((i,key,labels,label));checks['roots']+=1
        all_tags.append(tags)
    need(seen==set(range(6047)) and checks==dict(matched=40364,unmatched=6,fit_sets=10,roots=6047),'global membership')
    return all_tags,dict(checks)

def groups(labels,one,gold):
    need(type(gold) is int and gold in (0,1) and labels<=set((0,1)),'labels')
    if not labels:need(one is None,'orphan');return 'none','none'
    need(one in labels,'choice');simple='same' if one==gold else 'opposite'
    return ('mixed' if len(labels)>1 else simple),simple

def sigmoid(x):
    e=math.exp(-abs(x));return (1 if x>=0 else e)/(1+e)

def response(r,y):
    vals=r['logits'];pred=r['predictions'];n=len(y);need(r['n']==len(vals)==len(pred)==n and all(type(v) is int and v in (0,1) for v in pred),'binary decisions')
    need(all(len(v)==2 and all(type(t) is float and math.isfinite(t) for t in v) for v in vals),'logits')
    need([int(v>u) for u,v in vals]==pred,'cached argmax');score=[];ce=[]
    for (u,v),z,t in zip(vals,pred,y):
        p=sigmoid(v-u);other=math.exp(v-max(u,v))/(math.exp(u-max(u,v))+math.exp(v-max(u,v)));need(abs(other-p)<1e-13,'score arithmetic')
        diff=(v-u)*(1-2*t);ce.append(max(0.,diff)+math.log1p(math.exp(-abs(diff))));score.append((z,p))
    need(sum(a==t for a,t in zip(pred,y))==r['correct'] and abs(math.fsum(ce)/n-r['cross_entropy'])<1e-6,'earlier predictions');return score

def joint(gold,seed_pairs):
    need(len(seed_pairs)==2,'both starts');a=[]
    for (b,p),(r,u) in seed_pairs:
        a.append((int(b==gold),int(r==gold),p if gold else 1-p,u if gold else 1-u))
    return tuple(a)

def flip(t):return tuple(tuple(1-x for x in row) for row in t)

def cell(rows):
    need(len(rows)>0,'empty group');z={'roots':len(rows),'seeds':{}}
    for j,seed in enumerate(SEEDS):
        items=[r[j] for r in rows];b,r,u,v=zip(*items);cnt=dict(blocked=sum(b),retained=sum(r),fixed=sum(int(i>h) for h,i in zip(b,r)),lost=sum(int(i<h) for h,i in zip(b,r)))
        need(cnt['retained']-cnt['blocked']==cnt['fixed']-cnt['lost'],'paired counts')
        z['seeds'][str(seed)]=dict(**cnt,blocked_score=math.fsum(u),retained_score=math.fsum(v))
    return z

def pooled(c):
    z={k:sum(x[k] for x in c['seeds'].values()) for k in ('blocked','retained','fixed','lost','blocked_score','retained_score')};n=2*c['roots'];return dict(**z,decisions=n,effect=(z['fixed']-z['lost'])/n,score_delta=(z['retained_score']-z['blocked_score'])/n)

def binary_table(split):
    if min(len(split[t]) for t in SIGNS)<MIN:return None
    return {k:cell(split[k]) for k in SIGNS}

def strict_table(split):
    if any(0<len(split[t])<MIN for t in ('mixed',*SIGNS)):
        out={}
        for k in ('mixed',*SIGNS):
            if len(split[k])>=MIN:
                c=cell(split[k]);p=pooled(c);out[k]=dict(roots_nearest_100=100*round(len(split[k])/100),effect_whole_pp=round(100*p['effect']),score_change_whole_pp=round(100*p['score_delta']))
        return dict(mode='coarsened',groups=out)
    return dict(mode='complete',groups={k:cell(split[k]) for k in ('mixed',*SIGNS) if split[k]})

def standard(bands):
    eligible={k:sum(z['roots'] for z in v.values()) for k,v in bands.items() if v};n=sum(eligible.values())
    if len(eligible)<2:return None
    return dict(weights=eligible,roots=n,effects={t:{q:math.fsum(m*pooled(bands[k][t])[q] for k,m in eligible.items())/n for q in ('effect','score_delta')} for t in SIGNS})

def execute(cache,run,ref):
    pin(HERE/'DESIGN.md',DESIGN);s=read(run/'protocol.json',PROTOCOL);pin(ref/'protocol.json',PROTOCOL);d=run/'scores';audit=read(d/'audit.json',AUDIT);pin(ref/'audit.json',AUDIT);prior=read(ref/'strata.json',STRATA);pin(ref/'report.json',REPORT)
    rc=read(d/'receipt.json',audit['receipt']);report=read(d/'report.json',REPORT);fr=read(run/'freeze.json',audit['freeze']);marker=read(d/'marker.json',rc['marker'])
    need(s['manifest']==MANIFEST and s['no_teacher'] is True and all(t['original_test_opened'] is False and t['original_dev_opened'] is False for t in (s,report,fr,marker)),'no eval')
    need(prior['audit']==AUDIT and audit['report']==rc['report']==REPORT and audit['freeze']==marker['freeze']==report['freeze'] and all(t['protocol']==PROTOCOL for t in (audit,marker,report,fr)),'chain')
    need(set(fr['arms'])==set(s['order'])==set(rc['caches'])==set(report['models']) and len(s['order'])==20 and s['seeds']==audit['seed_order']==list(SEEDS) and s['policies']==list(ROLES),'paired set')
    roots,phrases,ry=data(cache);tags,proof=assignments(s,roots,phrases);del roots,phrases
    strict=defaultdict(list);resolved=defaultdict(list);bands={k:defaultdict(list) for k in BANDS};phrase=[];allrows=[];checks=0
    for k,batch in enumerate(tags):
        labels=[ry[i] for i,*_ in batch];models={};pat=Counter()
        for seed in SEEDS:
            for role in ROLES:
                name=f'{k}-{seed}-{role}';r=read(d/(name+'.json'),rc['caches'][name]);refrow=report['models'][name]
                need(r['arm']==name and r['indices']==s['folds'][k]['query_indices']==marker['folds'][k] and r['marker']==rc['marker'] and r['model']==fr['arms'][name]['model'] and all(r[t]==refrow[t] for t in ('n','correct','cross_entropy')),'cached identity')
                models[seed,role]=response(r,labels);checks+=len(labels)
        for j,(i,band_name,signs,one) in enumerate(batch):
            seed_pairs=[tuple(models[seed,r][j] for r in ROLES) for seed in SEEDS];z=joint(ry[i],seed_pairs);allrows.append(z);a,b=groups(signs,one,ry[i]);strict[a].append(z);resolved[b].append(z);bands[band_name][b].append(z)
            pat[''.join({-1:'-',0:'0',1:'+'}[t[1]-t[0]] for t in z)]+=1
            if b!='none':
                direct=joint(one,seed_pairs);phrase.append(direct);alternative=z if b=='same' else flip(z)
                need(all(abs(u-v)<1e-13 for x,y in zip(alternative,direct) for u,v in zip(x,y)),'orientations')
        need(pat==audit['patterns'][k],'paired patterns')
    need(sum(map(len,strict.values()))==sum(map(len,resolved.values()))==len(allrows)==6047 and checks==audit['decisions']==24188 and len(phrase)==5774,'sample')
    for k,grid in bands.items():
        v=cell([t for g in grid.values() for t in g]);old=prior['bands'][k];need(v['roots']==old['n'] and all(v['seeds'][seed][key]==val for seed,row in old['results'].items() for key,val in row.items()),'original strata')
    grid={k:binary_table(bands[k]) for k in BANDS[1:]};allc=cell(allrows);u=pooled(allc)
    need(u['blocked']==9747 and u['retained']==10994 and u['fixed']==1510 and u['lost']==263 and abs(u['effect']-report['mean'])<1.e-14,'prior totals')
    return dict(design=DESIGN,source=filehash(Path(__file__)),prior=dict(protocol=PROTOCOL,report=REPORT,audit=AUDIT,strata=STRATA),checks=dict(**proof,decisions=checks,caches=20),
        note='Post hoc on training folds only; no new prediction, selection or model evaluation.',minimum_roots=MIN,
        all_roots=allc,none=cell(strict['none']),strict=strict_table(strict),tie_resolved=binary_table(resolved),by_coverage=grid,standardized=standard(grid),phrase_reference=cell(phrase))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('run','cache','ref','out'):p.add_argument('--'+x,required=True,type=Path)
    a=p.parse_args();need(not a.out.exists(),'prior output');result=execute(a.cache,a.run,a.ref)
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print('checked',result['checks'],'report mode',result['strict']['mode'],'aggregate digest',filehash(a.out))

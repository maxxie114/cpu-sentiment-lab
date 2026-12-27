"""Post-hoc only; anonymous coverage/intensity bands from existing outputs, no forward pass."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,hashlib,math,struct

AUDIT='cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab'
LOCK='4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f'
LEVELS=('none','below_half','half_to_90','at_least_90')
SEEDS=(601,607)

def check(c,w):
    if not c:raise ValueError(w)

def h(p):
    s=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(131072),b''):s.update(x)
    return s.hexdigest()

def pin(p,key):check(p.is_file() and p.absolute()==p.resolve() and h(p)==key,'file binding');return p

def j(p,key):return json.loads(pin(p,key).read_bytes())

def packed(x):return struct.pack('<'+'i'*len(x),*x)

def binned(width,total):
    check(type(width) is int and type(total) is int and 0<=width<=total and total>0,'length')
    return 'none' if not width else 'below_half' if 2*width<total else 'half_to_90' if 10*width<9*total else 'at_least_90'

def coverage(query,phrases):
    # Collect distinct complete phrases, not occurrences. Ignore spans shorter than 4.
    hits=set()
    for width in range(4,len(query)+1):
        for i in range(len(query)-width+1):
            w=query[i:i+width]
            if w in phrases:hits.add(w)
    return hits

def match(phrases,exposed):
    g=defaultdict(lambda:[[],[]])
    for w,t in phrases.items():
        if len(w)>=4:g[len(w),t][w in exposed].append(w)
    a=set();b=set()
    for no,yes in g.values():
        stable=lambda w:hashlib.sha256(b'span-control-v1:'+packed(w)).hexdigest()
        for i,v in zip(sorted(yes,key=stable),sorted(no,key=stable)):a.add(i);b.add(v)
    check(a<=exposed and b.isdisjoint(exposed) and Counter((len(x),phrases[x]) for x in a)==Counter((len(x),phrases[x]) for x in b),'strata balance')
    return a,b

def masks(pred,y):
    check(type(pred) is list and len(pred)==len(y) and all(type(x) is int and x in (0,1) for x in pred),'binary')
    return [int(a==b) for a,b in zip(pred,y)]

def run(a):
    import numpy as np
    d=a.run/'scores';spec=j(a.run/'protocol.json',LOCK);au=j(d/'audit.json',AUDIT);rc=j(d/'receipt.json',au['receipt']);report=j(d/'report.json',au['report']);fr=j(a.run/'freeze.json',au['freeze'])
    check(au['protocol']==fr['protocol']==report['protocol']==LOCK and au['decisions']==24188 and rc['report']==au['report'],'audit links')
    base=a.cache/'base';refs=j(base/'record.json',j(a.cache/'manifest.json',spec['manifest'])['base'])['arrays']
    def load(key):return np.load(pin(base/(key+'.npy'),refs[key]),allow_pickle=False,mmap_mode='r')
    ids=load('root_ix').tolist();pool=set(ids);roots=load('tokens')[:66215];gold=load('gold').tolist();clean=[tuple(int(t) for t in x if t>=104) for x in roots];query=[clean[i] for i in ids]
    phrases={}
    for i,row in enumerate(clean):
        if i not in pool:check(phrases.setdefault(row,gold[i])==gold[i],'conflict')
    check(len(phrases)==60163 and not set(query).intersection(phrases),'dedup');folds=[int(hashlib.sha256(b'lexical-readout-v1:'+packed(sorted(w))).hexdigest()[:16],16)%5 for w in query]
    counts={l:dict(n=0,results={str(s):dict(blocked=0,retained=0,fixed=0,lost=0) for s in SEEDS}) for l in LEVELS};n_hit=0;references=0
    for k,m in enumerate(spec['folds']):
        withheld=[i for i,g in enumerate(folds) if g==k];check(len(withheld)==m['query_count'] and hashlib.sha256(packed(withheld)).hexdigest()==m['query_indices'],'membership')
        all_hits=[coverage(query[i],phrases) for i in withheld];exposed=set().union(*all_hits);left,right=match(phrases,exposed);check(len(left)==m['matched'],'matching count');n_hit+=sum(bool(z) for z in all_hits)
        for mode,drop in [('matched_block',left),('placebo',right)]:
            fit=[i for i,g in enumerate(folds) if g!=k]+[i+len(query) for i,z in enumerate(phrases) if z not in drop];check(hashlib.sha256(packed(fit)).hexdigest()==m['methods'][mode]['fit_hash'],'fit index identity');references+=1
        labels=[gold[ids[i]] for i in withheld];bits={}
        for s in SEEDS:
            for mode in ('matched_block','placebo'):
                name=f'{k}-{s}-{mode}';v=j(d/(name+'.json'),rc['caches'][name]);check(v['marker']==rc['marker'] and v['model']==fr['arms'][name]['model'] and v['indices']==m['query_indices'],'cache')
                z=masks(v['predictions'],labels);check(sum(z)==v['correct']==report['models'][name]['correct'],'old counts');bits[s,mode]=z
        for pos,i in enumerate(withheld):
            size=max((len(z) for z in all_hits[pos]&left),default=0);name=binned(size,len(query[i]));cell=counts[name];cell['n']+=1
            for s in SEEDS:
                x=bits[s,'matched_block'][pos];y=bits[s,'placebo'][pos];o=cell['results'][str(s)];o['blocked']+=x;o['retained']+=y;o['fixed']+=int(y>x);o['lost']+=int(y<x)
    check(n_hit==5774 and references==10 and sum(v['n'] for v in counts.values())==6047,'coverage audit')
    return dict(audit=AUDIT,policy='Longest exposed phrase retained in placebo but removed in matched_block divided by capped content length; [0], (0,.5), [.5,.9), [.9,1].',
                scope='Post hoc on previously scored training roots only. No inference, refit, causal identification or selection.',rosters_reconstructed=references,roots_with_any_span=n_hit,bands=counts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('cache','run','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=run(a)
    with a.out.open('x') as f:json.dump(r,f,sort_keys=True,indent=2);f.write('\n')
    for k,w in r['bands'].items():
        y=[sum(q[t] for q in w['results'].values()) for t in ('blocked','retained','fixed','lost')];print(k,w['n'],y,'pp',100*(y[1]-y[0])/(2*w['n']) if w['n'] else None)

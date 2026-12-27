"""Post-hoc: exact presence of either connective, with no extra model inference."""
from pathlib import Path
import json,hashlib,argparse

NAMES=('parent','557-null','557-true','563-null','563-true')
AUDIT='7ab14fe7588b8908aa7d0068f40ca15a6c9286df53eb03e74c4acbd918269832'
def check(b,why):
    if not b:raise ValueError(why)

def bound(f,expected):
    check(f.resolve()==f.absolute() and hashlib.sha256(f.read_bytes()).hexdigest()==expected,'digest');return json.loads(f.read_bytes())

def table(seq,y,p):
    check(set(p)==set(NAMES) and len(seq)==len(y)>0 and all(len(t)==len(y) and all(type(i) is int and i in (0,1) for i in t) for t in [y,*p.values()]),'inventory')
    check(all(x[0]==101 and x[-1]==102 and len(x)>2 for x in seq),'boundaries');out={}
    for flag,k in ((True,'either'),(False,'neither')):
        idx=[j for j,row in enumerate(seq) if bool(set(row[1:-1])&{2021,2348})==flag];check(len(idx)>0,'empty category')
        acc={n:sum(y[j]==t[j] for j in idx) for n,t in p.items()};v={}
        for cmp in ('true_minus_null','true_minus_parent','null_minus_parent'):
            a,b=cmp.split('_minus_');items=[]
            for seed in ('557','563'):
                left=seed+'-'+a;right=seed+'-'+b if b!='parent' else 'parent';chg=[int(p[left][i]==y[i])-int(p[right][i]==y[i]) for i in idx]
                items.append(dict(fixed=chg.count(1),lost=chg.count(-1)))
            v[cmp]=items
        out[k]=dict(n=len(idx),correct=acc,contrasts=v)
    return out

def generate(a):
    import evaluate_frozen as ev
    from frozen_cache import digest
    d=a.run/'dev';audit=bound(d/'audit.json',AUDIT);s=bound(a.run/'protocol.json',audit['protocol']);rc=bound(d/'receipt.json',audit['receipt']);r=bound(d/'report.json',audit['report']);check(rc['report']==audit['report'] and audit['checked']==4360,'audit')
    seq,_,y=ev.inputs(a.sst,a.tokenizer);check(s['rows']==ev.ROWS and digest(seq)==s['ordered_inputs'],'inputs')
    p={'parent':bound(a.parent/'dev'/s['anchor']/'prediction.json',s['parent_prediction'])['predictions']}
    for k,h in rc['caches'].items():p[k]=bound(d/(k+'.json'),h)['predictions']
    q=table(seq,y,p);check(all(sum(z['correct'][k] for z in q.values())==r['endpoints'][k]['correct'] for k in NAMES),'counts');check(min(z['n'] for z in q.values())>=20,'small stratum')
    return dict(audit=AUDIT,groups=q,scope='Post-hoc. Either exact WordPiece but/although anywhere vs neither. Not a clause-structure annotation or new primary endpoint.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','parent','sst','tokenizer','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=generate(a)
    with a.out.open('x') as f:json.dump(r,f,indent=2,sort_keys=True);f.write('\n')
    print(r['groups'])

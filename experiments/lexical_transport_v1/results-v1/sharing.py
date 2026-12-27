"""Post-hoc anonymous counts computed from already audited outputs, never another forward pass."""
from pathlib import Path
import argparse,json,hashlib
from collections import Counter
ORDER=('base','leading','full')
PARENTS=('old-l2sp-461','broad-l2sp-461','old-l2sp-467','broad-l2sp-467')
AUDIT='f0e61fc38116e47e1ed2c7c7cae3e632583f72c160f31bc64e571c177d61d7fb'

def need(b,s):
    if not b:raise ValueError(s)
def pin(path,key):
    need(path.absolute()==path.resolve() and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==key,'changed input');return json.loads(path.read_bytes())

def table(gold,p):
    names={k+'-'+m for k in PARENTS for m in ORDER};n=len(gold);need(set(p)==names and n>0,'arrays')
    need(all(len(v)==n and all(type(t) is int and t in (0,1) for t in v) for v in [gold,*p.values()]),'bad values')
    hist=Counter()
    for i,g in enumerate(gold):hist[''.join(str(sum(p[k+'-'+m][i]==g for k in PARENTS)) for m in ORDER)]+=1
    return dict(hist)

def summarize(hist):
    need(hist and all(len(k)==3 and set(k)<=set('01234') and type(n) is int and n>0 for k,n in hist.items()),'joint table')
    return dict(n=sum(hist.values()),all_wrong=hist.get('000',0),all_correct=hist.get('444',0),
                all_base_wrong=sum(c for k,c in hist.items() if k[0]=='0'),all_base_right=sum(c for k,c in hist.items() if k[0]=='4'),
                totals={m:sum(int(k[j])*n for k,n in hist.items()) for j,m in enumerate(ORDER)})

def operator(a):
    import evaluate_frozen as ev
    from frozen_cache import digest
    out=a.run/'dev';check=pin(out/'audit.json',AUDIT);spec=pin(a.run/'protocol.json',check['protocol']);rc=pin(out/'receipt.json',check['receipt']);report=pin(out/'report.json',check['report']);require=check['checked']==10464 and rc['report']==check['report'] and report['original_test_opened'] is False;need(require,'audit')
    seq,_,gold=ev.inputs(a.sst,a.tokenizer);need(digest(seq)==spec['input_digest'] and spec['ordered_rows']==ev.ROWS,'ordered input');p={}
    for k in PARENTS:
        for m in ORDER:
            name=k+'-'+m
            if m=='base':v=pin(a.parent/'dev'/k/'prediction.json',spec['prior'][k]['prediction'])
            else:v=pin(out/(name+'.json'),rc['caches'][name])
            p[name]=v['predictions'];need(sum(t==u for t,u in zip(p[name],gold))==report['endpoints'][name]['correct'],'accuracy')
    h=table(gold,p);return dict(audit=AUDIT,counts=h,order=list(ORDER),summary=summarize(h),scope='Post hoc. Counts of correct parents by method on reused SST development sentences. No routing or extra model pass.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['run','parent','sst','tokenizer','out']:ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();q=operator(a)
    with a.out.open('x') as f:json.dump(q,f,indent=2,sort_keys=True);f.write('\n')
    print(q['summary'])

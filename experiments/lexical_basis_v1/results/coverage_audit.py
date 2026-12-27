"""Post-hoc split of cached training-only outcomes. No Torch dependencies or model calls."""
import math,hashlib,json,argparse
from pathlib import Path
from collections import Counter

PLAN='979b6e4db5fad470e4cd054415fc44607e831fecd0b75559799d23f94055af84'
AUDIT='9aa3f041568f954ff9c52400b6fcb492c94d05624f703a0b54c80937afbc50c0'
HERE=Path(__file__).resolve().parent
ROLES=('aligned','rotated','uniform');PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,d):
    if sha(p)!=d:raise ValueError('record pin')
    return json.loads(p.read_bytes())

def run(cache,run,controls):
    import span_probe as p
    import numpy as np
    p.pin(HERE/'COVERAGE.md',PLAN);d=run/'scores';a=read(d/'audit.json',AUDIT);s=read(run/'protocol.json',a['protocol']);rc=read(d/'receipt.json',a['receipt']);report=read(d/'report.json',a['report']);fr=read(run/'freeze.json',a['freeze']);ref=read(p.HERE/'aggregate.json',s['sparse']);p.pin(Path(p.__file__),ref['source'])
    r,y,folds,w,labels=p.load(cache);ix=np.flatnonzero(folds==0);roots=[r[i] for i in ix];ex,hits=p.trie_check(roots,w);p.check(p.exposed(roots,w)==(ex,hits),'containment');kept=np.flatnonzero(folds!=0).tolist();swap=p.choose(w,labels,ex);p.check(ex==swap['matched_block'],'fully purged')
    fit=kept+[len(r)+j for j in range(len(w)) if j not in ex];p.check(hashlib.sha256(p.code(fit)).hexdigest()==ref['folds'][0]['methods']['purged']['fit_hash']==s['sample']['methods']['matched_block']['fit_hash'],'fit roster')
    def order(j):return len(w[j]),labels[j],hashlib.sha256(b'span-slot-v1:'+p.code(w[j])).digest(),j
    rotated=swap['placebo'];ordered=[i for i in fit if i-len(r) not in rotated]+[len(r)+j for j in sorted(rotated,key=order)]
    p.check(hashlib.sha256(p.code(ordered)).hexdigest()==s['sample']['methods']['matched_block']['ordered_hash'] and set(ix).isdisjoint(fit),'fit order');rows=r+w
    counts=Counter(t for i in fit for t in rows[i]);key=hashlib.sha256(p.code([counts[i] for i in range(30522)])).hexdigest();p.check(key==s['basis']['counts'],'frequency identity');groups={'missing':[],'covered':[]}
    for j,z in enumerate(roots):groups['missing' if any(t not in counts for t in z) else 'covered'].append(j)
    p.check(min(map(len,groups.values()))>=30 and sum(map(len,groups.values()))==1175,'size');truth=y[ix].tolist();out={k:dict(roots=len(z),models={},paired={}) for k,z in groups.items()}
    for seed in ['601','607']:
        correct={}
        for mode in ROLES:
            name=seed+'-'+mode
            if mode=='uniform':
                t=s['controls'][seed];v=read(controls/(t['name']+'.json'),t['cache']);identity=t['model'];marker=s['parent']['marker']
            else:v=read(d/(name+'.json'),rc['caches'][name]);identity=fr['models'][name];marker=rc['marker']
            p.check(v['model']==identity and v['marker']==marker and v['indices']==hashlib.sha256(p.code(ix)).hexdigest() and len(v['logits'])==1175 and v['predictions']==[int(t>u) for u,t in v['logits']],'cached identity')
            bit=correct[mode]=[int(h==k) for h,k in zip(v['predictions'],truth)];loss=[math.log1p(math.exp(-abs(diff)))+max(0,diff) for diff in (z[1-i]-z[i] for z,i in zip(v['logits'],truth))];p.check(sum(bit)==report['models'][name]['correct'] and abs(math.fsum(loss)/1175-report['models'][name]['ce'])<1e-12,'old outcome')
            for k,z in groups.items():out[k]['models'][name]=dict(correct=sum(bit[i] for i in z),sum_ce=math.fsum(loss[i] for i in z))
        for u,v in PAIRS:
            for k,z in groups.items():
                delta=[correct[u][i]-correct[v][i] for i in z];out[k]['paired'][seed+'-'+u+'_minus_'+v]=dict(fixed=delta.count(1),lost=delta.count(-1))
    return dict(audit=AUDIT,plan=PLAN,source=sha(Path(__file__)),counts=key,groups=out,post_hoc=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','run','controls','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();v=run(a.cache,a.run,a.controls)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    for k,x in v['groups'].items():
        print(k,x['roots'])
        for role in ROLES:
            z=[x['models'][s+'-'+role] for s in ['601','607']];print(role,[t['correct'] for t in z],sum(t['correct'] for t in z)*50/x['roots'],sum(t['sum_ce'] for t in z)/(2*x['roots']))
    print('coverage record',sha(a.out))

"""Public evidence checks, Python standard library only."""
import argparse,json,hashlib,math
from pathlib import Path
from sharing import PLAN,PRIOR,CODE,VOCAB,need,NAMES,gate

HERE=Path(__file__).resolve().parent
RESULT='4c058699db4f6da5f3a8b745ca5a60370f2ee82164961ffa69320cae605d52ed'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_bytes())

def row(z):
    n=z['n'];need(type(n) is int and 30<=n<=6047,'group size')
    for k in NAMES:
        t=z[k];need(type(t['correct']) is int and 0<=t['correct']<=n and 0<=t['sse']<math.inf and math.isclose(t['sse']/n,t['mse'],rel_tol=1e-12),'correct and loss')
    a,b=(z[k]['correct'] for k in NAMES);f,l=z['paired']['fixed'],z['paired']['lost']
    need(type(f) is type(l) is int and 0<=f<=min(a,n-b) and 0<=l<=min(b,n-a) and a-b==f-l,'paired counts')

def subtotal(parts,summary):
    for x in parts:row(x)
    need(sum(x['n'] for x in parts)==summary['n'],'total')
    for k in NAMES:
        need(sum(x[k]['correct'] for x in parts)==summary[k]['correct'] and math.isclose(math.fsum(x[k]['sse'] for x in parts),summary[k]['sse'],rel_tol=1e-12),'pooled counts')
    for k in ['fixed','lost']:need(sum(x['paired'][k] for x in parts)==summary['paired'][k],'switch totals')

def verify(r,p):
    need(r['design']==PLAN and r['prior']==PRIOR and r['dependency']==p['source']==CODE and r['vocab']==VOCAB,'bindings')
    m=r['mapping'];need((m['eligible'],m['groups'],m['fixed_singletons'],m['trigrams'])==(25652,38,5,6005) and m['rotation_digest']=='6474f2974c93fe506cb14532633d022ebef94be9488a58d04589ed08973823ba','rotation')
    z=r['summary'];old=p['summary']['purged'];folds=r['folds'];n=z['n'];need(n==p['n']==6047 and len(folds)==len(p['folds'])==5,'inventory');row(z);subtotal(folds,z)
    if r['slices'] is not None:need(set(r['slices'])=={'missing','covered'},'slices');subtotal(list(r['slices'].values()),z)
    for j,(v,b) in enumerate(zip(folds,p['folds'])):
        a=b['methods']['purged'];need(v['fold']==j==b['fold'] and v['n']==b['n_query'] and v['removed']==a['dropped']==b['n_exposed'],'full exclusion')
        need(v['fit_hash']==a['fit_hash'] and v['n_fit']==a['n_fit']==n-v['n']+p['unique_nonroot']-v['removed'],'purged identity')
    need(old['correct']==sum(x['methods']['purged']['correct'] for x in p['folds']) and math.isclose(old['mse'],math.fsum(x['methods']['purged']['sse'] for x in p['folds'])/n,rel_tol=1e-12),'prior result')
    need(len(r['checks'])==10 and {(x['method'],x['fold']) for x in r['checks']}=={(m,j) for m in NAMES for j in range(5)},'solver inventory')
    for d in r['checks']:need(0<=d['max_score_error']<1e-7 and 0<d['penalty']<math.inf and 1<=d['iterations']<=1000,'solvers')
    net=z['real']['correct'];delta=net-z['rotated']['correct'];margin=net-old['correct'];wins=sum(x['paired']['fixed']>x['paired']['lost'] for x in folds)
    verdict=margin*200>=n and delta*200>=n and wins>=4 and z['real']['sse']<min(z['rotated']['sse'],old['mse']*n)
    need(gate(z,old,folds)==r['gate'] and r['consider_transformer'] is verdict is all(r['gate'].values()),'gate')
    return delta,margin,wins,verdict

def run(prior=None):
    need(sha(HERE/'aggregate.json')==RESULT and sha(HERE/'DESIGN.md')==PLAN and sha(HERE/'prior.json')==PRIOR,'file digest');r=read('aggregate.json');p=read('prior.json')
    need(set(r['files'])=={'screen.py','sharing.py'} and all(sha(HERE/n)==v for n,v in r['files'].items()),'method source')
    if prior:need(sha(prior/'aggregate.json')==PRIOR and sha(prior/'span_probe.py')==CODE,'external PR53')
    return verify(r,p)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path);a=p.parse_args();u,v,w,ok=run(a.prior)
    print('All five fully purged training sets verified. Real minus rotated:',u,'real minus archived identity:',v,'folds ahead of rotation:',w,'advance:',ok)

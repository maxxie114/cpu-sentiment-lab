"""Offline public arithmetic checks only. No private arrays, models or per-root outputs."""
import hashlib,json,math
from pathlib import Path
BASE=Path(__file__).resolve().parent
PIN='2c9992278ecf50838f034327806b11e006e2584587e811677f92b6c265f3d584'
SECOND='6fc42193a2fee4ab31f201966b37a8adaf3c0d65dd65665387b5eb66a8bf7549'
def check(ok,why):
    if not ok:raise ValueError(why)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(r,v):
    n=r['rows'];sizes=r['fold_sizes'];check(sum(sizes)==n==r['groups']==6047 and len(sizes)==5 and min(sizes)>0 and r['content_positions']==139747,'roster')
    check(r['primary']=='full_minus_leading' and set(r['views'])=={'leading','full','tail','rounded','counts','permuted'},'design')
    base=r['views']['leading'];check(r['projection']['pca_reproduced'] and 0<r['projection']['variance_retained']<1 and abs(r['projection']['variance_retained']-v['variance_retained'])<1e-5,'PCA')
    check(v['aggregate']==PIN and set(v['checks'])=={'leading','full','rounded'},'independent')
    for name,q in r['views'].items():
        t=q['total'];check([c['n'] for c in q['folds']]==sizes and t['n']==n,'fold coverage')
        for k in ('n','correct','fixed','lost','sse'):check(math.isclose(t[k],math.fsum(j[k] for j in q['folds']),rel_tol=1e-12),'total')
        check(len(q['penalty'])==5 and all(0<p<math.inf for p in q['penalty']) and abs(q['correlation'])<=1,'readout')
        for u,b in zip(q['folds'],base['folds']):
            m=u['n'];check(0<=u['correct']<=m and 0<=u['fixed']<=min(u['correct'],m-b['correct']) and 0<=u['lost']<=min(b['correct'],m-u['correct']) and u['sse']>=0,'bounds')
            check(u['fixed']-u['lost']==u['correct']-b['correct'],'pair')
        check(t['correct']/n==q['agreement'] and t['sse']/n==q['mse'],'rates')
        if name in v['checks']:
            z=v['checks'][name];check(z['by_fold']==[c['correct'] for c in q['folds']] and all(z[k]==t[k] for k in ('correct','fixed','lost')),'alternate counts')
            check(0<=z['sse_error']/n<1e-5 and 0<=z['max_relative_penalty_error']<1e-5,'alternate arithmetic')
    check(r['difference']==(r['views']['full']['total']['correct']-base['total']['correct'])/n,'primary')

def main():
    f=BASE/'aggregate.json';g=BASE/'second.json';check(h(f)==PIN and h(g)==SECOND,'evidence hash');r=read(f);check(h(BASE/'DESIGN.md')==r['design'] and h(BASE/'readout.py')==r['source'],'method pins');verify(r,read(g))
    print('Checked 6 feature views, 5 training folds and 3 independently reconstructed views.')
    for k,x in r['views'].items():print(k,x['total']['correct'],'/',r['rows'],round(100*x['agreement'],3),'percent')
    print('Full minus leading:',round(100*r['difference'],4),'pp. Training probe only, not an independent student result.')
if __name__=='__main__':main()

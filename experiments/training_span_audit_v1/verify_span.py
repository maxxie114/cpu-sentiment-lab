"""Public arithmetic only, no private rows, Python standard library."""
import argparse,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD='2c9992278ecf50838f034327806b11e006e2584587e811677f92b6c265f3d584'
RESULT='0473f604b89b8972b08ddff0a65a468be4aefcdd027ef8e3f7f077d6062741fe'
NAMES={'all','matched_block','placebo','purged'}

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def need(v,why):
    if not v:raise ValueError(why)

def verify(q,prev):
    n=q['n'];z=q['folds'];need(n==prev['rows']==6047 and q['nonroot_rows']==66215-n and q['unique_nonroot']==60163,'roster')
    need(len(z)==5 and [f['fold'] for f in z]==list(range(5)) and [v['n_query'] for v in z]==prev['fold_sizes'] and sum(v['n_query'] for v in z)==n,'fold IDs')
    need(sum(v['roots_with_span'] for v in z)==q['coverage'] and set(q['summary'])==NAMES,'coverage')
    need(q['primary']=='placebo_minus_matched_block' and set(q['paired'])=={q['primary'],'all_minus_purged'},'contrasts')
    fits=set();gaps=[]
    for v in z:
        t=v['n_query'];rows=v['methods'];a=v['n_matched'];b=v['n_exposed'];need(0<=v['roots_with_span']<=t and 0<a<=b<=q['unique_nonroot'] and set(rows)==NAMES,'fold count')
        for name,c in rows.items():
            drops=dict(all=0,matched_block=a,placebo=a,purged=b)[name];need(c['dropped']==drops and c['n_fit']==n-t+q['unique_nonroot']-drops and 0<=c['correct']<=t,'fit counts')
            need(0<=c['max_score_error']<1e-7 and 0<c['penalty']<math.inf and 0<c['sse']<math.inf and 1<=c['iterations']<=1000,'numerics');fits.add(c['fit_hash']);gaps.append(c['max_score_error'])
        need(rows['matched_block']['fit_hash']!=rows['placebo']['fit_hash'] and ((rows['matched_block']==rows['purged'])==(a==b)),'fit identity')
        need(set(v['paired'])==set(q['paired']),'pairs')
        for name,p in v['paired'].items():
            left,right=[rows[k]['correct'] for k in name.split('_minus_')]
            need(0<=p['fixed']<=min(left,t-right) and 0<=p['lost']<=min(right,t-left) and p['fixed']-p['lost']==left-right,'direction')
    need(len(fits)==q['solver_count'] and max(gaps)==q['max_abs_error'],'solver count')
    for name,c in q['summary'].items():
        need(c['correct']==sum(v['methods'][name]['correct'] for v in z) and c['agreement']==c['correct']/n and math.isclose(c['mse'],sum(v['methods'][name]['sse'] for v in z)/n,rel_tol=1e-12),'pooled')
    for name,v in q['paired'].items():
        need(all(sum(f['paired'][name][k] for f in z)==v[k] for k in ('fixed','lost')) and (v['fixed']-v['lost'])/n==v['difference'],'paired totals')
    need(q['manifest']==prev['manifest'] and prev['views']['counts']['total']['correct']==4506,'earlier reference')

def main(prior=None):
    f=ROOT/'aggregate.json';need(sha(f)==RESULT,'aggregate pin');q=read(f);prev=ROOT/'prior-readout.json';need(sha(prev)==q['prior']==OLD,'old result')
    need(sha(ROOT/'span_probe.py')==q['source'] and sha(ROOT/'DESIGN.md')==q['design'],'methods')
    if prior:need(sha(prior)==OLD,'external prior')
    verify(q,read(prev));print(q['coverage'],'/',q['n'],'training roots have a matching span;',q['solver_count'],'distinct fit sets.')
    for name,v in q['paired'].items():print(name,'fixed/lost:',v['fixed'],v['lost'],'difference pp:',round(100*v['difference'],4))
    print('Training-only simulation; not a student or held-out score.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path);main(p.parse_args().prior)

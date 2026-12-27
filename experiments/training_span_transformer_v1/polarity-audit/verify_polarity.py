"""Public arithmetic and parent-record checks. No data, NumPy or model required."""
from pathlib import Path
import argparse,json,hashlib,math

HERE=Path(__file__).resolve().parent
PINS={'aggregate.json':'b213defdad387376f819bff53cc369b0222e18e229995c55f8ee6ccb3ed27dc6',
      'checked.json':'9e7a900bf94fdbb460508ece86c254c843883d24239e72030f0045272dcd9a25',
      'prior/report.json':'fcf2f4ca03cfd026f4ed5b2931efd89bf91a6e7aa2807530348f07ddc65ad38b',
      'prior/strata.json':'bc3f773ef6d7a15b2aedba1036f0a2d32743f208bc03091dfdb53d973da64c5e',
      'prior/audit.json':'cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab'}
SEEDS=('601','607');COUNTS=('blocked','retained','fixed','lost');SCORES=('blocked_score','retained_score');KEYS=COUNTS+SCORES
BANDS=('below_half','half_to_90','at_least_90');SIGNS=('same','opposite')

def require(v,s):
    if not v:raise ValueError(s)

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):return json.loads((HERE/k).read_bytes())
def close(x,y):return math.isclose(x,y,abs_tol=1.e-10,rel_tol=1.e-13)

def inspect_cell(v):
    require(set(v)=={'roots','seeds'} and set(v['seeds'])==set(SEEDS),'cell shape');n=v['roots'];require(type(n) is int and 30<=n<=6047,'root minimum')
    for row in v['seeds'].values():
        require(set(row)==set(KEYS) and all(type(row[x]) is int and 0<=row[x]<=n for x in COUNTS),'counts');b,r,f,l=(row[k] for k in COUNTS)
        require(r-b==f-l and f<=min(n-b,r) and l<=min(n-r,b),'pairs');require(all(type(row[k]) in (int,float) and 0<=row[k]<=n for k in SCORES),'score bounds')
        for k in ('blocked','retained'):
            require(row[k]*.5-1.e-10<=row[k+'_score']<=(row[k]+n)*.5+1.e-10,'argmax bound')

def add(cells):
    return dict(roots=sum(v['roots'] for v in cells),seeds={s:{k:sum(v['seeds'][s][k] for v in cells) for k in KEYS} for s in SEEDS})

def equal(x,y,why):
    require(x['roots']==y['roots'] and all(close(x['seeds'][s][k],y['seeds'][s][k]) for s in SEEDS for k in KEYS),why)

def complement(v):
    n=v['roots'];out={}
    for s,r in v['seeds'].items():
        out[s]=dict(blocked=n-r['blocked'],retained=n-r['retained'],fixed=r['lost'],lost=r['fixed'],blocked_score=n-r['blocked_score'],retained_score=n-r['retained_score'])
    return dict(roots=n,seeds=out)

def delta(z):
    n=2*z['roots'];a=[sum(r[v] for r in z['seeds'].values())/n for v in ('blocked','retained','blocked_score','retained_score')];return (a[1]-a[0],a[3]-a[2])

def check_old(c,old):
    require(c['roots']==old['n'] and all(c['seeds'][s][k]==old['results'][s][k] for k in COUNTS for s in SEEDS),'old band')

def verify(q,r,prior,a):
    require(q['checks']==dict(matched=40364,unmatched=6,fit_sets=10,roots=6047,decisions=24188,caches=20) and q['minimum_roots']==30,'audit coverage')
    require(q['prior']['protocol']==r['protocol']==a['protocol'] and q['prior']['audit']==prior['audit']==PINS['prior/audit.json'] and q['prior']['strata']==PINS['prior/strata.json'] and q['prior']['report']==a['report']==PINS['prior/report.json'],'history')
    require(r['original_test_opened'] is False and r['original_dev_opened'] is False and a['decisions']==24188 and a['roots']==r['rows']==6047 and a['seed_order']==[601,607],'evaluation scope')
    for name in ('all_roots','none','phrase_reference'):inspect_cell(q[name])
    total=q['all_roots'];require(total['roots']==6047 and q['phrase_reference']['roots']==5774,'unit');check_old(q['none'],prior['bands']['none'])
    for j,seed in enumerate(SEEDS):
        cor=total['seeds'][seed];d=r['by_seed'][j];require(d['seed']==int(seed) and cor['fixed']==d['fixed'] and cor['lost']==d['lost'],'old paired totals')
        for column,pol in [('blocked','matched_block'),('retained','placebo')]:
            require(cor[column]==sum(r['models'][f'{k}-{seed}-{pol}']['correct'] for k in range(5)),'old decisions')
    require(close(delta(total)[0],r['mean']),'old net effect');tie=q['tie_resolved'];require(set(tie)==set(SIGNS),'resolved group keys')
    for z in tie.values():inspect_cell(z)
    equal(add([tie['same'],tie['opposite'],q['none']]),total,'three-way reconstruction')
    equal(add([tie['same'],complement(tie['opposite'])]),q['phrase_reference'],'phrase orientation')
    strict=q['strict'];grp=strict['groups'];require(set(grp)<=set(SIGNS+('mixed',)),'strict keys')
    if strict['mode']=='coarsened':
        require(len(grp)<3 and set(grp)==set(SIGNS),'complementary suppression')
        for z in grp.values():
            require(set(z)=={'roots_nearest_100','effect_whole_pp','score_change_whole_pp'} and all(type(t) is int for t in z.values()) and 0<=z['roots_nearest_100']<=5800 and z['roots_nearest_100']%100==0 and max(abs(z['effect_whole_pp']),abs(z['score_change_whole_pp']))<=100,'coarsening')
    elif strict['mode']=='complete':
        for z in grp.values():inspect_cell(z)
        equal(add([*grp.values(),q['none']]),total,'strict reconstruction')
    else:raise ValueError('mode')
    grid=q['by_coverage'];require(set(grid)==set(BANDS),'coverage bands');eligible={}
    for k,row in grid.items():
        if row is None:continue
        require(set(row)==set(SIGNS),'paired band labels')
        for z in row.values():inspect_cell(z)
        merged=add(list(row.values()));check_old(merged,prior['bands'][k]);eligible[k]=merged['roots']
    if len(eligible)==3:
        for sign in SIGNS:equal(add([g[sign] for g in grid.values()]),tie[sign],'coverage reconstruction')
    std=q['standardized'];n=sum(eligible.values())
    if len(eligible)<2:require(std is None,'not comparable')
    else:
        require(std['weights']==eligible and std['roots']==n and set(std['effects'])==set(SIGNS),'common coverage weights')
        for sign in SIGNS:
            for j,term in enumerate(('effect','score_delta')):
                w=sum(delta(grid[k][sign])[j]*(count/n) for k,count in eligible.items());require(close(w,std['effects'][sign][term]),'common coverage effect')

def run(prior=None):
    for name,t in PINS.items():
        require(h(HERE/name)==t,'local file pin')
        if prior and name.startswith('prior/'):require(h(prior/Path(name).name)==t,'external evidence')
    q=read('aggregate.json');check=read('checked.json');require(h(HERE/'polarity.py')==q['source'] and h(HERE/'DESIGN.md')==q['design'] and h(HERE/'check_cached.py')==check['source'],'method pin')
    require(check['aggregate']==PINS['aggregate.json'] and check['audit']==PINS['prior/audit.json'] and check['fit_index_sets']==10 and check['roots']==6047 and check['decisions']==24188 and check['strict_disclosure_checked'] is True and check['score_means_checked']==44 and 0<=check['max_mean_discrepancy']<1e-12,'independent check')
    verify(q,read('prior/report.json'),read('prior/strata.json'),read('prior/audit.json'));return q

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path);q=run(p.parse_args().prior)
    print('Verified lineage, decision totals, paired orientations, coverage and score sums; training folds only.')
    print('Strict:',q['strict']['mode'],'(privacy rule).')
    for name,v in {**q['tie_resolved'],'none':q['none'],'direct phrase reference':q['phrase_reference']}.items():print(name,v['roots'],'roots; retained minus blocked (hard, score) pp:',*[round(100*x,4) for x in delta(v)])

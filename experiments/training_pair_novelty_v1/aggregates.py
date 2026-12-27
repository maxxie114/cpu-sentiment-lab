"""Portable audit of disclosure-safe counts. Standard library only."""
from collections import Counter
from fractions import Fraction
import math,itertools
from anchors import (ROOT,MANIFEST,PRIOR,PINS,SEEDS,METHODS,FOLDS,SIZES,need,near,
                     name,h,link,load,chain,pin,enc)

PLAN='1cf387c9d4631dd4d60815ae44491e946216c3e9de4df6f57211ef46a4689a16'
SEAL='b9b794fbabab272b1ab623275e972116566a92c91e4e643420cfe0c7bc54ef76'
HALVES=('higher','lower');SETS=('full','balanced');CONTROLS=('uniform','rotated')
N_HIGH={'1':622,'2':602,'3':605,'4':607}

def hashstr(x):return type(x) is str and len(x)==64 and set(x)<=set('0123456789abcdef')
def count(x,n):return type(x) is int and 0<=x<=n

def memberships(data,lex=None,net=None,prior=None):
    need(data['plan']==PLAN and data['lineage']==PINS and data['sparse']==PRIOR and set(data['folds'])==set(FOLDS),'coverage scope')
    if lex is not None:bindings=link(lex,net)
    if prior is not None:need(prior['manifest']==MANIFEST,'training source')
    for k,z in data['folds'].items():
        a=z['roster'];g=z['groups'];edge=z['tie'];u=Fraction(edge['last_higher']);v=Fraction(edge['first_lower'])
        need(1>=u>=v>=0 and edge['higher_at_edge']>0 and int(u==v)==int(edge['lower_at_edge']>0),'median ties')
        need(set(g)==set(SETS) and all(set(t)==set(HALVES) for t in g.values()),'group inventory')
        need(a['queries']==SIZES[k] and a['additional_exclusions']==(2,2,1,1)[int(k)-1] and a['fit']==(56718,57225,56964,56863)[int(k)-1],'roster size')
        need(g['full']['higher']['n']==N_HIGH[k] and g['full']['lower']['n']==SIZES[k]-N_HIGH[k],'half split')
        for section in SETS:
            for side,p in g[section].items():
                n=p['n'];need(n>0 and hashstr(p['length_profile']) and hashstr(p['member_hash']),'profile commitments')
                need(n<=p['tokens']<=62*n and p['pair_positions']==p['tokens']-n and count(p['unseen_pairs'],p['pair_positions']) and count(p['no_pair'],n),'pair inventory')
                need(0<=p['mean_absent']<=1 and (p['mean_absent']>=float(u)-1e-12 if side=='higher' else p['mean_absent']<=float(v)+1e-12),'novelty direction')
                need(count(p['unseen_unigram_roots'],n) and p['unseen_unigram_roots']<=p['unseen_unigram_positions']<=p['tokens'] and n-p['no_pair']-p['unseen_unigram_roots']<=p['eligible']<=n-max(p['no_pair'],p['unseen_unigram_roots']),'unigram coverage')
                if section=='balanced':
                    need(p['eligible']==n<=g['full'][side]['eligible'] and p['no_pair']==p['unseen_unigram_positions']==0 and p['unseen_pairs']<=g['full'][side]['unseen_pairs'],'matched cohort')
        p,q=g['balanced'].values();need(all(p[z]==q[z] for z in ('n','tokens','pair_positions','length_profile')),'length matching')
        if prior is not None:
            base=prior['folds'][int(k)];purge=base['methods']['purged'];need(base['n_query']==a['queries'] and purge['n_fit']==a['fit'] and purge['fit_hash']==a['fit_hash'],'PR53 cohort')
        if lex is not None:
            need(bindings[k]==a,'parent membership')
            for v in lex['fr']['fits'][a['fit_hash']].values():
                need(v['vocab']==z['vocabulary'] and v['width']==z['words']+z['pairs'] and v['unknown_features']==z['unknown_binary'] and v['empty_queries']==z['empty'],'dictionary identity')


def step_pmf(groups):
    # Direct sum-of-draws recurrence, independent of NumPy polynomial powers.
    mass=[1.];offset=0;dropped=0.
    for hist in groups:
        sizes=Counter();n=sum(hist.values());need(n>0,'empty component')
        for k,num in hist.items():sizes[k.count('+')-k.count('-')]+=num
        lo=min(sizes);hi=max(sizes);weights=[(u-lo,c/n) for u,c in sorted(sizes.items())]
        if lo==hi:offset+=lo*n;continue
        for _ in range(n):
            vec=[0.]*(len(mass)+hi-lo);offset+=lo
            for delta,wt in weights:
                for j,p in enumerate(mass):vec[j+delta]+=p*wt
            l=0;r=len(vec)
            while l+1<r and vec[l]<1e-20:dropped+=vec[l];l+=1
            while l+1<r and vec[r-1]<1e-20:r-=1;dropped+=vec[r]
            mass=vec[l:r];offset+=l
    need(abs(math.fsum(mass)-1.)<1e-9 and dropped<1e-10,'truncated mass')
    return offset,mass


def net_limits(law):
    offset,mass=law;need(abs(math.fsum(mass)-1.)<1e-9,'distribution mass');cdf=list(itertools.accumulate(mass));out=[]
    for x in (.025,.975):
        pos=next(j for j,y in enumerate(cdf) if y>=x);need(cdf[pos]-x>1e-9 and (not pos or x-cdf[pos-1]>1e-9),'unstable quantile');out.append(pos+offset)
    return out


def difference(higher,lower):
    off1,x=higher;off2,y=lower;z=[0.]*(len(x)+len(y)-1)
    for i,a in enumerate(x):
        for j,b in enumerate(reversed(y)):z[i+j]+=a*b
    return off1-off2-len(y)+1,z


def validate_cell(cell,n):
    need(cell['roots']==n and set(cell['methods'])==set(METHODS) and set(cell['patterns'])==set(CONTROLS),'cell structure')
    for z in cell['methods'].values():
        need(set(z)==set(SEEDS),'two fixed starts')
        for t in z.values():need(count(t['correct'],n) and 0<=t['cost']<math.inf and t['cost']+1e-9>=(n-t['correct'])*math.log(2),'per-start counts or loss')
    for m,pat in cell['patterns'].items():
        need(sum(pat.values())==n and all(type(v) is int and v>0 and len(c)==2 and set(c)<=set('0+-') for c,v in pat.items()),'paired patterns')
        for i,seed in enumerate(SEEDS):
            x,y=[cell['methods'][t][seed]['correct'] for t in ('aligned',m)]
            f,b=[sum(num for c,num in pat.items() if c[i]==sym) for sym in '+-']
            need(x-y==f-b and f<=min(x,n-y) and b<=min(n-x,y),'repairs and regressions')


def verify_cells(cov,folds,net=None):
    need(set(folds)==set(FOLDS),'fold coverage')
    for k,z in folds.items():
        need(set(z)==set(SETS) and all(set(t)==set(HALVES) for t in z.values()),'subsets')
        for study in SETS:
            for side in HALVES:validate_cell(z[study][side],cov['folds'][k]['groups'][study][side]['n'])
        for side in HALVES:
            a=z['full'][side];b=z['balanced'][side]
            for method in METHODS:
                for seed in SEEDS:
                    x,y=[p['methods'][method][seed] for p in (a,b)]
                    need(0<=x['correct']-y['correct']<=a['roots']-b['roots'] and x['cost']>=y['cost']-1e-10,'balanced inclusion')
            for m in CONTROLS:
                need(all(a['patterns'][m].get(c,0)>=num for c,num in b['patterns'][m].items()),'nested signs')
        if net is not None:
            parent=net['q']['folds'][k];rows=z['full'].values()
            for m in METHODS:
                for seed in SEEDS:
                    old=parent['methods'][m]['seeds'][seed];need(old['n']==SIZES[k] and sum(t['methods'][m][seed]['correct'] for t in rows)==old['correct'] and near(math.fsum(t['methods'][m][seed]['cost'] for t in rows)/old['n'],old['ce']),'PR67 endpoint')
            for m in CONTROLS:
                code='aligned_minus_'+m;hist=sum((Counter(y['patterns'][m]) for y in rows),Counter())
                need(hist==net['a']['patterns'][k][code],'PR67 patterns')
                for i,seed in enumerate(SEEDS):
                    src=parent['contrasts'][code]['seeds'][seed];f,b=[sum(num for c,num in hist.items() if c[i]==sym) for sym in '+-'];need(f==src['fixed'] and b==src['lost'],'PR67 switches')


def reduce_group(cov,folds,study,side,which=FOLDS):
    cells=[folds[k][study][side] for k in which];profiles=[cov['folds'][k]['groups'][study][side] for k in which];n=sum(t['roots'] for t in cells);den=2*n
    out=dict(roots=n,decisions=den,mean_length=sum(p['tokens'] for p in profiles)/n,mean_novelty=math.fsum(p['mean_absent']*p['n'] for p in profiles)/n,unseen_unigram_roots=sum(p['unseen_unigram_roots'] for p in profiles),methods={},changes={})
    for mode in METHODS:
        vals=[t['methods'][mode][seed] for t in cells for seed in SEEDS];cnt=sum(t['correct'] for t in vals);out['methods'][mode]=dict(correct=cnt,accuracy=cnt/den,ce=math.fsum(t['cost'] for t in vals)/den)
    for m in CONTROLS:
        a,b=out['methods']['aligned'],out['methods'][m];hist=sum((Counter(y['patterns'][m]) for y in cells),Counter())
        fixed,lost=[sum(c.count(t)*v for c,v in hist.items()) for t in '+-'];starts=[sum(((c[j]=='+')-(c[j]=='-'))*num for c,num in hist.items()) for j in range(2)]
        need(sum(starts)==fixed-lost==a['correct']-b['correct'],'aggregate net')
        out['changes'][m]=dict(fixed=fixed,lost=lost,net=fixed-lost,seed_net=starts,delta=(fixed-lost)/den,loss_delta=a['ce']-b['ce'])
    return out


def summarize(cov,folds,bounds):
    summary={}
    for study in SETS:
        out=summary[study]={s:reduce_group(cov,folds,study,s) for s in HALVES};hi,lo=[out[s] for s in HALVES];den=hi['decisions'];need(den==lo['decisions'],'equal groups');out['interaction']={}
        for m in CONTROLS:
            u,v=hi['changes'][m],lo['changes'][m];net=u['net']-v['net'];z=out['interaction'][m]=dict(net=net,delta=net/den,loss_delta=u['loss_delta']-v['loss_delta'])
            if study=='full':
                for target,key in [(u,'higher'),(v,'lower'),(z,'interaction')]:target['interval']=[t/den for t in bounds[m][key]]
    return summary


def verify(cov,r,net=None):
    need(r['plan']==PLAN and r['membership']==SEAL and r['parent']==PINS['students']['audit'] and r['new_predictions']==r['new_fits']==0,'run scope')
    a=r['audit'];need(a['endpoints']==24 and a['decisions']==29232 and a['roots']==4872 and 0<=a['max_mean_loss_error']<1e-12,'audit size');folds=r['folds'];verify_cells(cov,folds,net)
    bounds=r['bounds'];need(set(bounds)==set(CONTROLS),'comparisons')
    for m in CONTROLS:
        laws={s:step_pmf([folds[k]['full'][s]['patterns'][m] for k in FOLDS]) for s in HALVES}
        laws['interaction']=difference(laws['higher'],laws['lower'])
        need({s:net_limits(pmf) for s,pmf in laws.items()}==bounds[m],'paired quantiles')
    z=summarize(cov,folds,bounds)
    for m,expected in [('uniform',(384,283)),('rotated',(426,287))]:
        need(tuple(sum(z['full'][s]['changes'][m][k] for s in HALVES) for k in ('fixed','lost'))==expected,'replication totals')
    return z

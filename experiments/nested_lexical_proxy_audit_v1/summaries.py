"""Reconstruct public contrasts from fold summaries. No NumPy required."""
import math,json,itertools
from collections import Counter
from anchors import (FOLDS,SEEDS,VIEWS,CONTROLS,METHODS,TESTS,SIZES,PLAN,PINS,
                     need,near,link)


def count(x,maximum):return type(x) is int and 0<=x<=maximum

def transitions(hist):
    per=[]
    for j in range(2):
        per.append(tuple(sum(n for code,n in hist.items() if code[j]==t) for t in '+-'))
    return per


def quantiles(groups):
    # Independent of the operator's Fourier computation. Tiny discarded tails are bounded.
    probs=[1.];offset=n=0;discarded=0.
    for hist in groups:
        num=sum(hist.values());n+=num;need(num>0,'empty fold')
        counts=Counter()
        for key,t in hist.items():counts[key.count('+')-key.count('-')]+=t
        lo=min(counts);hi=max(counts);weights=[(i-lo,v/num) for i,v in sorted(counts.items())]
        if hi==lo:offset+=num*lo;continue
        for _ in range(num):
            vec=[0.]*(len(probs)+hi-lo);offset+=lo
            for j,w in weights:
                for i,p in enumerate(probs):vec[i+j]+=w*p
            l=0;u=len(vec)
            while u-l>1 and vec[l]<1.e-20:discarded+=vec[l];l+=1
            while u-l>1 and vec[u-1]<1.e-20:u-=1;discarded+=vec[u]
            offset+=l;probs=vec[l:u]
    need(abs(math.fsum(probs)-1)<1e-9 and discarded<1e-10,'mass')
    cdf=list(itertools.accumulate(probs));result=[]
    for level in [.025,.975]:
        i=next(j for j,x in enumerate(cdf) if x>=level)
        need(cdf[i]-level>1e-9 and (not i or level-cdf[i-1]>1e-9),'ambiguous quantile')
        result.append(offset+i)
    return result


def validate_fold(k,v,lex=None,net=None):
    n=SIZES[k];need(v['roots']==n and count(v['disagree'],n),'root count')
    need(set(v['agreement'])==set(v['by_truth'])==set(VIEWS) and set(v['patterns'])==set(CONTROLS) and set(v['margins'])==set(METHODS),'roles')
    for m in METHODS:
        need(set(v['margins'][m])==set(SEEDS),'seeds')
        for seed,info in v['margins'][m].items():
            need(0<info['mean_abs']<math.inf and all(set(info[key])==set(VIEWS) and all(abs(x)<=1 for x in info[key].values()) for key in ('cosine','alternate')),'margin stats')
    totals={}
    for q in VIEWS:
        d=v['by_truth'][q];need(set(d)=={'right','wrong'} and all(count(t['roots'],n) and t['roots']>0 for t in d.values()) and d['right']['roots']+d['wrong']['roots']==n,'truth count')
        if lex is not None:
            old=lex['q']['policies']['purged']['folds'][int(k)]['methods'][q]
            need(old['correct']==d['right']['roots'] and old['n']==n,'lexical total')
        for t in d.values():
            size=t['roots'];need(set(t['correct'])==set(t['loss_sums'])==set(METHODS) and set(t['changes'])==set(CONTROLS),'methods')
            for m in METHODS:
                need(len(t['correct'][m])==len(t['loss_sums'][m])==2,'two starts')
                for ok,cost in zip(t['correct'][m],t['loss_sums'][m]):
                    need(count(ok,size) and 0<=cost<math.inf and cost+1.e-8>=(size-ok)*math.log(2),'conditional totals')
            for m in CONTROLS:
                z=t['changes'][m];need(len(z['fixes'])==len(z['losses'])==2,'two change counts')
                for a,b,fix,lost in zip(t['correct']['aligned'],t['correct'][m],z['fixes'],z['losses']):
                    need(count(fix,min(a,size-b)) and count(lost,min(b,size-a)) and a-b==fix-lost,'conditional pairing')
        for m in METHODS:
            need(len(v['agreement'][q][m])==2,'two agreement counts')
            for j,seed in enumerate(SEEDS):
                g=d['right']['correct'][m][j]+d['wrong']['roots']-d['wrong']['correct'][m][j]
                need(v['agreement'][q][m][j]==g,'binary identity')
                h=sum(t['correct'][m][j] for t in d.values());ce=math.fsum(t['loss_sums'][m][j] for t in d.values())/n
                old=totals.setdefault((m,seed),(h,ce));need(h==old[0] and near(ce,old[1]),'same outcomes')
                if net is not None:
                    parent=net['q']['folds'][k]['methods'][m]['seeds'][seed]
                    need(h==parent['correct'] and n==parent['n'] and near(ce,parent['ce']),'student total')
    # Each pair of proxy agreement counts implies the same discordant cohort.
    for m in METHODS:
        for j in (0,1):
            ar,ap=[v['agreement'][q][m][j] for q in VIEWS];diff=v['disagree']
            need(abs(ar-ap)<=diff and diff<=ar+ap<=2*n-diff and (ar+ap-diff)%2==0,'proxy subset')
    for m in CONTROLS:
        bins=v['patterns'][m];need(set(bins)==set(TESTS),'tests')
        for key,hist in bins.items():
            need(sum(hist.values())==n and all(len(a)==2 and set(a)<=set('0+-') and type(t) is int and t>0 for a,t in hist.items()),'pattern inventory')
        for q in VIEWS:
            r,w=[v['by_truth'][q][t]['changes'][m] for t in ('right','wrong')]
            for j,(to,away) in enumerate(transitions(bins[q])):
                need(to==r['fixes'][j]+w['losses'][j] and away==r['losses'][j]+w['fixes'][j],'movement accounting')
                need(to-away==v['agreement'][q]['aligned'][j]-v['agreement'][q][m][j],'movement net')
                if net is not None:
                    parent=net['q']['folds'][k]['contrasts']['aligned_minus_'+m]['seeds'][SEEDS[j]]
                    need(r['fixes'][j]+w['fixes'][j]==parent['fixed'] and r['losses'][j]+w['losses'][j]==parent['lost'],'paired reference')
        # On discordance plain reverses the direction of every ratio change.
        sub=bins['specificity'];need(n-sub.get('00',0)<=v['disagree'],'disagreement size')
        for code in itertools.product('+-0',repeat=2):
            t=''.join(code);flip=t.translate(str.maketrans('+-','-+'))
            different=sub.get(t,0) if t!='00' else v['disagree']-(n-sub.get('00',0))
            reverse=sub.get(flip,0) if t!='00' else different
            same=bins['ratio'].get(t,0)-different
            need(0<=same<=n-v['disagree'] and same+reverse==bins['plain'].get(t,0),'specificity')


def summarize(folds,bounds=None):
    cells=list(folds.values());n=sum(v['roots'] for v in cells);den=2*n
    out=dict(roots=n,decisions=den,discordant=sum(v['disagree'] for v in cells),policies={},contrasts={},proxy_correct={})
    for q in VIEWS:out['proxy_correct'][q]=sum(f['by_truth'][q]['right']['roots'] for f in cells)
    for m in METHODS:
        abs_mean=math.fsum(t['mean_abs']*v['roots'] for v in cells for t in v['margins'][m].values())/den
        a={q:sum(sum(v['agreement'][q][m]) for v in cells) for q in VIEWS}
        c={q:math.fsum(t['cosine'][q]*v['roots'] for v in cells for t in v['margins'][m].values())/den for q in VIEWS}
        groups=[t for v in cells for t in v['by_truth']['ratio'].values()]
        out['policies'][m]=dict(mean_abs=abs_mean,cosine=c,agreement=a,correct=sum(sum(t['correct'][m]) for t in groups),ce=math.fsum(sum(t['loss_sums'][m]) for t in groups)/den)
    for m in CONTROLS:
        row=out['contrasts'][m]={}
        for q in TESTS:
            hist=sum((Counter(v['patterns'][m][q]) for v in cells),Counter());t=transitions(hist);a,b=[sum(y[j] for y in t) for j in (0,1)];factor=2 if q=='specificity' else 1
            record=dict(toward=a,away=b,per_seed_net=[u-w for u,w in t],net=factor*(a-b),pp=100*factor*(a-b)/den,both_toward=hist['++'],both_away=hist['--'],opposite=hist['+-']+hist['-+'])
            if bounds is not None:record['interval_pp']=[100*factor*x/den for x in bounds[m][q]]
            if q in VIEWS:
                record['by_truth']={}
                for status in ('right','wrong'):
                    group=[v['by_truth'][q][status] for v in cells];nn=2*sum(t['roots'] for t in group)
                    fixes,losses=[sum(sum(t['changes'][m][field]) for t in group) for field in ('fixes','losses')]
                    costs={r:math.fsum(sum(t['loss_sums'][r]) for t in group)/nn for r in ('aligned',m)}
                    record['by_truth'][status]=dict(decisions=nn,fixes=fixes,losses=losses,net=fixes-losses,delta_ce=costs['aligned']-costs[m])
                record['cosine_delta']=out['policies']['aligned']['cosine'][q]-out['policies'][m]['cosine'][q]
            row[q]=record
        need(row['specificity']['net']==row['ratio']['net']-row['plain']['net'],'difference of effects')
    out['max_alternate_cosine_gap']=max(abs(x['cosine'][q]-x['alternate'][q]) for v in cells for m in METHODS for x in v['margins'][m].values() for q in VIEWS)
    return out


def check(r,lex=None,net=None):
    need(r['plan']==PLAN and r['parents']==PINS and r['name']=='lexical_proxy_alignment_v1','prior pins')
    a=r['audit'];need(a['student_decisions']==29232 and a['proxy_decisions']==9744 and a['solver_arrays']==16 and 0<=a['max_solver_margin_gap']<1e-4 and 0<=a['max_mean_loss_gap']<1e-12 and 0<=a['max_cosine_gap']<1e-12,'independent checks')
    folds=r['folds'];need(set(folds)==set(r['cohorts'])==set(FOLDS),'four folds only')
    if lex is not None and net is not None:need(link(lex,net)==r['cohorts'],'rosters')
    for k in FOLDS:
        v=r['cohorts'][k];need(v['queries']==SIZES[k] and v['fit']==[56718,57225,56964,56863][int(k)-1] and v['additional_exclusions']==[2,2,1,1][int(k)-1],'membership')
        validate_fold(k,folds[k],lex,net)
    b=r['net_intervals'];need(set(b)==set(CONTROLS) and all(set(x)==set(TESTS) for x in b.values()),'bound count')
    for m in CONTROLS:
        for q in TESTS:need(quantiles([folds[k]['patterns'][m][q] for k in FOLDS])==b[m][q],'empirical quantiles')
    return summarize(folds,b)

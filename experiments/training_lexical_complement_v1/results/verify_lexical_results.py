"""Public arithmetic, integrity and repeated-root accounting. No private inputs required."""
from pathlib import Path
import argparse,hashlib,json,math,itertools
from verify_lexical_lock import need,h,read,validate,external,LOCK,POL,SEEDS
E=Path(__file__).resolve().parent/'evidence'
AUDIT='b656b81f93c838c978d88b00e6e8c0583cdfead72a765fc675a7126e50cefcad'
FEATURES='c3ddbb5713555580808f3e2f58568bd245f9eb781e2b432f225cb706aa153797'
SINGLE=('ratio','plain');DUAL=('student','ratio_pool','plain_pool');NAMES=SINGLE+DUAL
PAIRS=(('ratio_pool','student'),('ratio','plain'),('plain_pool','student'),('ratio_pool','plain_pool'),('ratio','student'),('plain','student'))
KEYS=tuple(u+'_minus_'+v for u,v in PAIRS)

def close(x,y):return math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12)
def ishash(v):return isinstance(v,str) and len(v)==64 and set(v)<=set('0123456789abcdef')

def fit_checks(s,fr,proof,lines):
    need(fr["protocol"]==LOCK==proof['protocol'] and proof['rosters']==9 and proof['score_pairs']==21838 and proof['scale_commitments']==18,'input verification')
    fit=fr['fits'];tags={r['fit_hash']:(f,r) for f in s['folds'] for r in f['methods'].values()};need(set(tags)==set(fit) and len(fit)==9,'fit hashes');labels=set();problems=[];items=[]
    for key,views in fit.items():
        f,m=tags[key];need(set(views)==set(SINGLE) and all(views['plain'][k]==views['ratio'][k] for k in ('vocab','width','unknown_features','empty_queries')),'matched columns')
        for name,t in views.items():
            need(t['method']==name and t['fit_hash']==key and t['protocol']==LOCK and t['query_hash']==f['indices'] and t['fold']==f['fold'] and t['n_fit']==m['n_fit'] and t['n']==f['n'],'membership')
            need(t['width']>0 and 0<=t['empty_queries']<=t['n'] and t['unknown_features']>=0 and all(ishash(t[x]) for x in ('score','scale','vocab','check')),'identifiers')
            need(0<t['peak_mib']<4096 and 0<t['elapsed_s']<math.inf and 0<t['cpu_s']<math.inf,'resource ledger');p=t['numerics'];a=p['newton'];b=p['lbfgs'];need(ishash(p['coefficient_commitment']) and 0<=a['gradient']<1e-7 and a['iterations']<40 and 0<b['iterations']<=2000 and 0<=a['objective']<math.inf and abs(a['objective']-b['objective'])<1e-6,'stationarity')
            need(close(p['margin_bound'],math.sqrt(2)*a['gradient']/.25) and p['min_abs_margin']>p['margin_bound']>=0 and 0<=p['max_margin_gap']<1.e-4,'margin bound')
            labels.add(f"sealed {f['fold']} {name} {key[:12]} {m['n_fit']} {f['n']} {round(t['elapsed_s'],3)}");items.append(t)
    need(len(items)==len(labels)==18 and len(lines)==21 and set(lines[1:19])==labels and lines[19]=='freeze '+proof['freeze'],'training log')
    need(sum(v['n'] for v in items)==21838 and max(z['numerics']['max_margin_gap'] for z in items)==proof['max_abs_gap'],'solver summary')
    return dict(fit_seconds=math.fsum(z['elapsed_s'] for z in items),cpu_s=math.fsum(z['cpu_s'] for z in items),peak_mib=max(z['peak_mib'] for z in items))


def score(z,n):
    need(z['n']==n and type(z['correct']) is int and 0<=z['correct']<=n and close(z['accuracy'],z['correct']/n),'score')
    need(0<=z['loss_sum']<math.inf and close(z['ce'],z['loss_sum']/n) and z['loss_sum']+1e-9>=(n-z['correct'])*math.log(2),'loss')

def amount(m,role,seed):return m[role]['starts'][str(seed)]['correct'] if role in DUAL else m[role]['correct']

def check_pairs(z,plus,minus,n,first,second):
    need(z['fixed']==plus and z['lost']==minus and z['n']==n and close(z['difference'],(plus-minus)/n) and plus-minus==first-second,'paired orientation')
    need(0<=plus<=min(first,n-second) and 0<=minus<=min(second,n-first),'discordance bounds')

def summary(agg,pattern,n,folds=None):
    m=agg['methods'];need(set(m)==set(NAMES) and set(agg['pairs'])==set(pattern)==set(KEYS),'method inventory')
    for k in NAMES:
        z=m[k];score(z,n if k in SINGLE else n*2)
        if k in DUAL:
            need(set(z['starts'])=={'601','607'},'starts')
            for t in z['starts'].values():score(t,n)
            need(z['correct']==sum(y['correct'] for y in z['starts'].values()) and close(z['loss_sum'],sum(y['loss_sum'] for y in z['starts'].values())),'two-start totals')
        if folds:
            vec=[x['methods'][k] for x in folds];need(sum(t['correct'] for t in vec)==z['correct'] and close(sum(t['loss_sum'] for t in vec),z['loss_sum']),'fold totals')
            if k in DUAL:
                for b,r in z['starts'].items():need(sum(t['starts'][b]['correct'] for t in vec)==r['correct'] and close(sum(t['starts'][b]['loss_sum'] for t in vec),r['loss_sum']),'start totals')
    for key,(l,r) in zip(KEYS,PAIRS):
        z=agg['pairs'][key];width=1 if l in SINGLE and r in SINGLE else 2;hist=pattern[key];need(sum(hist.values())==n and all(len(code)==width and set(code)<=set('0+-') and type(t) is int and t>0 for code,t in hist.items()),'root patterns')
        fixed=lost=0
        for j in range(width):
            a,b=[sum(cnt for pattern,cnt in hist.items() if pattern[j]==sign) for sign in '+-'];fixed+=a;lost+=b
            if width==2:check_pairs(z['starts'][str(SEEDS[j])],a,b,n,amount(m,l,SEEDS[j]),amount(m,r,SEEDS[j]))
        check_pairs(z,fixed,lost,n*width,m[l]['correct']*n*width//m[l]['n'],m[r]['correct']*n*width//m[r]['n']);need(close(z['ce_change'],m[l]['ce']-m[r]['ce']),'contrast CE')
        if folds:need(len(z['interval'])==2 and -1<=z['interval'][0]<=z['difference']<=z['interval'][1]<=1,'interval')
    # A mean probability must call a disagreement with one of its components only.
    for role in SINGLE:
        for seed in SEEDS:
            pool=agg['pairs'][role+'_pool_minus_student']['starts'][str(seed)];source=agg['pairs'][role+'_minus_student']['starts'][str(seed)]
            need(pool['fixed']<=source['fixed'] and pool['lost']<=source['lost'],'pool disagreements')
            need(m[role+'_pool']['starts'][str(seed)]['ce']<=.5*(m[role]['ce']+m['student']['starts'][str(seed)]['ce'])+1e-12,'probability convexity')

def outcomes(s,q,pattern,a):
    need(q['primary']==KEYS[0] and q['draws']==a['draws']==20000 and q['rng']==20270108 and a['intervals']==12 and a['max_ce_error']<1e-12 and (a['student_decisions'],a['unique_lexical_decisions'],a['roots'])==(12094,21838,6047),'outcome plan')
    need(set(q['policies'])==set(pattern)==set(POL),'policy keys')
    for pol in POL:
        x=q['policies'][pol];fs=x['folds'];hist=pattern[pol];need(len(hist)==len(fs)==5,'fold count');pooled={k:{} for k in KEYS}
        for j,(v,g) in enumerate(zip(fs,hist)):
            n=s['folds'][j]['n'];summary(v,g,n)
            for seed in SEEDS:
                r=v['methods']['student']['starts'][str(seed)];prior=s['controls'][f'{j}-{seed}-matched_block']['earlier'];need(prior['correct']==r['correct'] and abs(prior['cross_entropy']-r['ce'])<1e-6,'student control')
            for k,m in g.items():
                for code,t in m.items():pooled[k][code]=pooled[k].get(code,0)+t
        summary(x['all'],pooled,6047,fs)
    x,y=[q['policies'][k] for k in POL];need(x['folds'][0]==y['folds'][0] and pattern[POL[0]][0]==pattern[POL[1]][0],'fold 0 reuse');need(set(q['changed'])==set(NAMES) and q['changed']['student']==0 and x['all']['methods']['student']==y['all']['methods']['student'],'sensitivity student')
    for k,count in q['changed'].items():
        delta=abs(x['all']['methods'][k]['correct']-y['all']['methods'][k]['correct']);need(type(count) is int and delta<=count<=x['all']['methods'][k]['n'] and (count-delta)%2==0,'flip counts')
    z=x['all']['methods'];u=z['ratio_pool'];v=z['student'];test=dict(net=u['correct']-v['correct']>=121,both=all(u['starts'][k]['correct']>v['starts'][k]['correct'] for k in ('601','607')),folds=sum(m['methods']['ratio_pool']['correct']>m['methods']['student']['correct'] for m in x['folds'])>=4,loss=u['ce']<v['ce'],beats_plain=u['correct']>z['plain_pool']['correct'],purged_positive=y['all']['methods']['ratio_pool']['correct']>v['correct'])
    need(q['gate']==a['gate']==test and q['consider_transfer'] is all(test.values()),'decision rule')

def quantiles(bins):
    # Direct numerical convolution of the primary paired bootstrap's empirical distribution.
    offset=0;v=[1.];n=0;pruned=0.
    for row in bins:
        k=row[KEYS[0]];t=sum(k.values());p=[0.]*5;n+=t
        for key,value in k.items():p[key.count('+')-key.count('-')+2]+=value/t
        for _ in range(t):
            out=[0.]*(len(v)+4);offset-=2
            for i,u in enumerate(p):
                if u:
                    for j,b in enumerate(v):out[i+j]+=u*b
            left=0;right=len(out)
            while left+1<right and out[left]<1.e-20:pruned+=out[left];left+=1
            while left+1<right and out[right-1]<1.e-20:right-=1;pruned+=out[right]
            offset+=left;v=out[left:right]
    need(pruned<1e-10 and abs(math.fsum(v)-1.)<1.e-9,'convolution');cdf=list(itertools.accumulate(v));return [(offset+next(i for i,t in enumerate(cdf) if t>=q))/(2*n) for q in (.025,.975)]

def run(protocol=None,sparse=None,previous=None):
    local=E.parent/'protocol.json';need(h(local)==LOCK,'protocol');s=read(local);validate(s);external(s,sparse,previous)
    if protocol:need(h(protocol)==LOCK,'original design')
    path=lambda k:E/(k+'.json');need(h(path('audit'))==AUDIT and h(path('features'))==FEATURES,'audit hashes');a,g,fr,rc,m,q,pat=[read(path(k)) for k in ('audit','features','freeze','receipt','marker','report','patterns')]
    need(a['protocol']==m['protocol']==LOCK and h(path('freeze'))==a['freeze']==m['freeze']==g['freeze'] and h(path('receipt'))==a['receipt'] and h(E.parent/'check_features.py')==g['source'],'audit lineage')
    need(set(rc)=={'marker','report','patterns'} and all(h(path(t))==d for t,d in rc.items()) and m['original_dev_opened'] is False and m['original_test_opened'] is False,'outcome records')
    stats=fit_checks(s,fr,g,(E/'training.log').read_text().splitlines());outcomes(s,q,pat,a);return stats,q,pat
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ['protocol','sparse','previous']:cli.add_argument('--'+key,type=Path)
    t,q,pat=run(**vars(cli.parse_args()));print('18 fits, 21,838 unique lexical decisions, 12,094 cached student decisions; no new Transformer inference.');print(t)
    for pol in POL:
        pair=q['policies'][pol]['all']['pairs'][KEYS[0]];check=quantiles(pat[pol]);need(max(abs(x-y) for x,y in zip(check,pair['interval']))<=.001,'simulation agreement');print(pol,'primary (pp)',round(100*pair['difference'],5),'resampled',[round(100*x,5) for x in pair['interval']],'convolution',[round(100*x,5) for x in check])
    print('Consider testing single-student transfer:',q['consider_transfer'],'(not independent evidence)')

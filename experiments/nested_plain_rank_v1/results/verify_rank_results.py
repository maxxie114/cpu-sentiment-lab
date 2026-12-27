"""Public records only. Another implementation of the conditional paired quantiles."""
from pathlib import Path
from collections import Counter
import json,math,hashlib,argparse,itertools
from verify_order_lock import ROOT,LOCK,SEEDS,CONTROL,read,load,validate,h,links,need
E=ROOT/'evidence';ASSIGN='7924de8ecbca512bea6378eeb50ca9c4f9b0ff96c47209adbd7c0b9f9f7a1ef8'
AUDIT='0938c6777b531052fed5fc146a17673b1a652843546ab6b6c0e3eb33e1a3584e'

def sha(x,compact=False):
    raw=json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False) if compact else json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n'
    return hashlib.sha256(raw.encode()).hexdigest()

def tag(t):return type(t) is str and len(t)==64 and set(t)<=set('0123456789abcdef')
def near(x,y):return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12)
def key(seed,mode):return f'1-{seed}-{mode}'

def assignment(s,t,lines,parent=None):
    need(t['protocol']==LOCK and t['parent_targets']==s['parent_targets'] and len(t['parts'])==5,'teacher links');z=t['summary'];n=z['n'];need(n==s['fit'] and z['rotation_mean']==s['rotation_mean'] and z['rotation_changed']==s['rotation_changed'] and z['count_floor']==math.ceil(n/4) and z['mean_floor']==.1*s['rotation_mean'],'cutoffs')
    need(len(lines)==8 and lines[-2]=='assignment '+ASSIGN+' admitted '+str(z['admitted']),'target log');parts=t['parts'];unique=set()
    for i,p in enumerate(parts):
        need(p['fold']==i and p['binding']==LOCK and p['view']=='plain' and p['query']==[11344,11344,11344,11343,11343][i] and p['fit']+p['query']==n,'fit membership')
        need(p['width']>0 and p['unknown']>=0 and all(tag(p[k]) for k in ('vocab','scale','fit_hash','query_hash','newton','alternate')),'fit identity');unique.update([p['newton'],p['alternate']])
        import struct
        need(p['scale']==hashlib.sha256(struct.pack('<d',1.)*p['width']).hexdigest(),'unit features')
        if parent:
            orig=parent[4]['folds']['1']['parts'][i];need(orig['scale']!=p['scale'] and all(orig[k]==p[k] for k in ('fit','query','fit_hash','query_hash','vocab','width','unknown','fold')),'feature dictionary')
        g=p['numerics'];grad=g['newton']['gradient'];need(0<=grad<1e-7 and near(math.sqrt(2)*grad/.25,g['margin_bound']) and g['min_abs_margin']>g['margin_bound'] and 0<=g['max_margin_gap']<1e-4 and abs(g['newton']['objective']-g['lbfgs']['objective'])<1e-6,'solver check')
        need(lines[1+i]==f"inner {i} {p['fit']} {p['query']} {round(p['wall_s'],5)}" and 0<p['cpu_s']<math.inf and 0<p['wall_s']<math.inf and 0<p['peak_mib']<4096,'fit ledger')
    need(len(unique)==10 and sum(p['query'] for p in parts)==n,'target coverage');votes=[]
    need(set(z['solutions'])=={'newton','alternate'},'both solvers')
    for v in z['solutions'].values():
        need(v['groups']==s['groups'] and v['singletons']==s['singletons'] and 0<=v['plain_ties']<=n-s['groups'] and 0<=v['changed']<=n-s['singletons'] and 0<=v['mean_abs_change']<=1,'cell totals')
        passed=v['changed']*4>=n and v['mean_abs_change']>=z['mean_floor'];need(v['pass_displacement'] is passed and tag(v['probability_hash']) and tag(v['donor_hash']),'displacement');votes.append(passed)
    need(all(votes)==z['admitted'] is True,'admission');p,q=z['solutions'].values();need(z['different_slots']==0 and z['mean_rank_sensitivity']==0. and p==q and p['probability_hash']!=s['ratio_target'],'observed solver stability')
    return dict(teacher_s=math.fsum(v['wall_s'] for v in parts),teacher_cpu=math.fsum(v['cpu_s'] for v in parts),teacher_peak=max(v['peak_mib'] for v in parts),changed=p['changed'],mean=p['mean_abs_change'],relative=p['mean_abs_change']/z['rotation_mean'])


def training(s,t,x,fr,lines,parent=None):
    need(fr['protocol']==x['protocol']==LOCK and fr['parent']==x['parent']==s['parent_freeze'] and fr['assignment']==x['assignment']==sha(t)==ASSIGN and fr['execution']==sha(x),'training chain')
    need(set(x['arms'])==set(fr['models'])==set(s['order']) and len(set(fr['models'].values()))==2 and len(lines)==10,'two states');wall=cpu=charged=peak=0.;size=0;count=0;tags=set()
    for j,seed in enumerate(SEEDS):
        outer=key(seed,'plain_rank');inner=key(seed,'aligned');z=x['arms'][outer];q=z['done'];mid=z['midpoint'];term=z['terminal'];ledger=z['ledger'];b=q['binding'];need(tag(b) and q['name']==inner and q['initial']==s['initial'][seed] and q['steps']==1184 and len(ledger)==6,'execution slot')
        if parent:
            original=parent[3]['arms'][inner];schedule=parent[0]['folds']['1']['schedules'][seed]['passes'];method=t['summary']['solutions']['newton']['probability_hash']
            need(sha(dict(protocol=LOCK,targets=ASSIGN,arm=inner,method=method,ordered=s['ordered'],passes=schedule),True)==b,'assignment link')
            for m in CONTROL:
                ref=parent[3]['arms'][key(seed,m)]
                for k in ('midpoint','terminal'):
                    need(all(z[k][a]==ref[k][a] for a in ('trace','rng','step')),'parent stream')
                need(q['target']!=ref['done']['target'] and term['model']!=ref['done']['model'],'treatment')
        line=lines[1+4*j].split();need(line[:2]==['next',outer] and int(line[2])>=int(line[3])==s['storage']-13500000*j,'storage');u=0.
        for i in range(3):
            op=ledger[f'{i:04d}.open'];cl=ledger[f'{i:04d}.closed'];need(op==dict(prior=u,binding=b,maximum=min(90.,180.-u)) and cl['opening']==sha(op) and 0<=cl['elapsed']<=op['maximum'],'time ledger');u+=cl['elapsed'];count+=1
            if i==0:continue
            p=mid if i==1 else term;kind='trace' if i==1 else 'commit';dt=p['wall_s' if i==1 else 'seconds']
            need(p['binding']==b and p['step']==592*i and all(tag(p[k]) for k in ('trace','rng','model','stats')) and lines[1+4*j+i]==f"{kind} {inner} {p['step']} {round(u,6)}",'stream')
            need(0<dt<=cl['elapsed'] and 0<p['cpu_s']<math.inf and 0<p['peak_mib']<4096,'resource records');wall+=dt;cpu+=p['cpu_s'];peak=max(peak,p['peak_mib'])
        need(q['charged_s']==u<=180 and tag(q['target']) and tag(mid['target']) and q['target']!=mid['target'] and q['trace']==term['trace'] and q['model']==term['model']==fr['models'][outer] and q['midpoint']==sha(mid) and q['history']==sha(term),'terminal chain')
        need(term['previous'] is None and 0<term['bytes']<=13500000 and tag(term['payload']) and sha(q)==z['done_hash'] and lines[4+4*j]=='done '+inner+' '+z['done_hash'],'state');size+=term['bytes'];tags.add(term['payload']);charged+=u
    need(count==6 and len(tags)==2,'states or reservations')
    return dict(steps=2368,closures=count,bytes=size,charged=charged,training_s=wall,cpu_s=cpu,peak=peak)


def empirical(hist):
    # Forward recurrence on the probability generating polynomial with very small tails trimmed.
    n=sum(hist.values());steps=Counter();dropped=0.;mass=[1.];origin=0
    for code,num in hist.items():steps[code.count('+')-code.count('-')]+=num
    for _ in range(n):
        p=[0.]*(len(mass)+4);origin-=2
        for step,num in steps.items():
            factor=num/n
            for i,w in enumerate(mass):p[i+2+step]+=factor*w
        i=0;j=len(p)
        while i+1<j and p[i]<1e-20:dropped+=p[i];i+=1
        while i+1<j and p[j-1]<1e-20:j-=1;dropped+=p[j]
        mass=p[i:j];origin+=i
    need(abs(math.fsum(mass)-1)<1e-9 and dropped<1e-10,'mass');cdf=list(itertools.accumulate(mass))
    return [(origin+next(i for i,x in enumerate(cdf) if x>=u))/(2*n) for u in (.025,.975)]


def linked(s,fr,m,rc,q,a,parent=None):
    need(m['parent_audit']==s['parent_audit'] and m['query_hash']==s['query_hash'] and set(m['prior_caches'])==set(s['cached_controls']) and len(set(m['prior_caches'].values()))==6,'old caches')
    need(all(t['original_test_opened'] is False and t['original_dev_opened'] is False for t in (s,m,fr)) and q['independent'] is False and q['selection'] is False,'scope')
    need(all(t['protocol']==LOCK and t['assignment']==ASSIGN and t['freeze']==sha(fr) for t in (m,q,a)) and sha(rc)==a['receipt'] and sha(m)==rc['marker'] and sha(q)==rc['report']==a['report'],'audit links')
    need(set(rc['caches'])==set(s['order']) and len(set(rc['caches'].values())|set(m['prior_caches'].values()))==8 and all(tag(z) for z in list(rc['caches'].values())+list(m['prior_caches'].values())),'cache inventory')
    if parent:
        oldrc,oldq=parent
        for name,t in m['prior_caches'].items():
            _,seed,mode=name.split('-');ref=oldq['folds']['1']['methods'][mode]['seeds'][seed];z=q['models'][name]
            need(oldrc['caches'][name]==t and z['correct']==ref['correct'] and z['n']==ref['n'] and near(z['ce'],ref['ce']),'old endpoint')


def outcomes(s,q,a):
    n=s['queries'];need(q['primary']==s['primary'] and q['roots']==a['roots']==n==1244 and a['new_decisions']==2*n and a['cached_decisions']==6*n and 0<=a['max_ce_error']<1e-12,'counts');z=q['pooled'];models=q['models']
    need(set(models)==set(s['order']+s['cached_controls']) and set(z)==set(CONTROL)|{'plain_rank'} and set(q['contrasts'])==set(a['patterns'])==set(CONTROL),'methods')
    for m,v in z.items():
        paired=[models[key(seed,m)] for seed in SEEDS]
        need(all(y['n']==n and type(y['correct']) is int and 0<=y['correct']<=n and 0<=y['ce']<math.inf and n*y['ce']>=(n-y['correct'])*math.log(2)-1e-8 for y in paired),'per start')
        need(v['correct']==sum(y['correct'] for y in paired) and v['n']==n*2 and v['accuracy']==v['correct']/(n*2) and near(v['ce'],sum(y['ce'] for y in paired)/2),'pooled')
    for m,v in q['contrasts'].items():
        hist=a['patterns'][m];need(sum(hist.values())==n and all(len(k)==2 and set(k)<=set('0+-') and type(y) is int and y>0 for k,y in hist.items()),'sign counts');fix=lost=0
        for j,seed in enumerate(SEEDS):
            f,b=[sum(size for k,size in hist.items() if k[j]==symbol) for symbol in '+-'];x,y=[models[key(seed,r)]['correct'] for r in ('plain_rank',m)]
            need(v['seeds'][seed]==dict(fixed=f,lost=b) and f-b==x-y and f<=min(x,n-y) and b<=min(n-x,y),'switches');fix+=f;lost+=b
        need(v['fixed']==fix and v['lost']==lost and v['n']==n*2 and v['difference']==(fix-lost)/(n*2) and near(v['ce_change'],z['plain_rank']['ce']-z[m]['ce']),'net changes')
        need(empirical(hist)==v['interval'],'paired quantiles')


def run(protocol=None,**kwargs):
    s=load(ROOT/'protocol.json',LOCK);validate(s);parent=links(s,**kwargs)
    if protocol:need(h(protocol)==LOCK,'external prefit')
    t=load(E/'assignment.json',ASSIGN);a=load(E/'audit.json',AUDIT);x,fr,m,rc,q=[read(E/(k+'.json')) for k in ('execution','freeze','marker','receipt','report')]
    costs=assignment(s,t,(E/'targets.log').read_text().splitlines(),parent);costs.update(training(s,t,x,fr,(E/'training.log').read_text().splitlines(),parent));old=None
    if parent:
        folder=kwargs['parent']/'evidence';audit=parent[1];old=(load(folder/'receipt.json',audit['receipt']),load(folder/'report.json',audit['report']))
    linked(s,fr,m,rc,q,a,old);outcomes(s,q,a);return costs,q

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parent','proposal','baseline','nested','lexical','protocol'):p.add_argument('--'+k,type=Path)
    costs,q=run(**vars(p.parse_args()));print('Training fold 1 only. Two new students, six cached controls.');print(costs)
    for m in CONTROL:
        v=q['contrasts'][m];print('plain-ranked minus',m,'net',v['fixed']-v['lost'],'pp',round(100*v['difference'],4),'paired bounds',[round(100*x,4) for x in v['interval']])

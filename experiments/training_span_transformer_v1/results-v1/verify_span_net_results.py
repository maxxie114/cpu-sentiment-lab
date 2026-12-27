"""Independent Python standard library verification of anonymous public evidence."""
import argparse,hashlib,itertools,json,math,statistics
from pathlib import Path
from span_strata import LOCK,AUDIT,LEVELS,SEEDS,h,check,packed

BASE=Path(__file__).resolve().parent/'evidence'
EXEC='2ab0523f2daf1eb15dfa5d8519aefb3695b6ce48a5dd9198db75936df3c73d2e'
N=6047;POL=('matched_block','placebo')

def read(p):return json.loads(p.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def canon(v):return (json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def near(x,y):return math.isclose(x,y,abs_tol=1e-13,rel_tol=1.e-13)

def roster(s,prior):
    check(s['no_teacher'] is True and s['policies']==list(POL) and s['seeds']==list(SEEDS) and s['parameters']==1062786,'student')
    check(s['order']==[f'{k}-{seed}-{mode}' for k in range(5) for i,seed in enumerate(SEEDS) for mode in (POL if (i+k)%2==0 else POL[::-1])],'order')
    check(len(s['folds'])==len(prior['folds'])==5 and len(s['plans'])==10 and sum(x['query_count'] for x in s['folds'])==N==s['rows']==prior['n'],'root inventory')
    check(s['epochs']==4 and s['batch']==192 and len(set(s['initial'].values()))==2 and s['manifest']==prior['manifest'],'input identity')
    for k,(f,ref) in enumerate(zip(s['folds'],prior['folds'])):
        check(f['fold']==ref['fold']==k and f['query_count']==ref['n_query'] and f['matched']==ref['n_matched'] and f['overlap_roots']==ref['roots_with_span'],'fold membership')
        a,p=[f['methods'][role] for role in POL]
        check(p['exposed_phrases_left']==ref['n_exposed']==f['matched']+a['exposed_phrases_left'] and all(a[v]==p[v] for v in ('positive','positions','n')),'matched inputs')
        check(a['ordered_hash']!=p['ordered_hash'] and a['fit_hash']!=p['fit_hash'],'policy identity')
        for policy in POL:
            x,y=f['methods'][policy],ref['methods'][policy];check(x['n']==y['n_fit'] and x['fit_hash']==y['fit_hash'],'earlier training indices')
        for seed in SEEDS:
            x=s['plans'][f'{k}-{seed}'];u=math.ceil(a['n']/192);check(x['per_epoch']==u and x['steps']==u*4 and x['checkpoints']==[u*2,u*4] and len(set(x['epoch_digests']))==4,'schedule')

def training(s,fr,ex,lines):
    check(ex['verified_payloads']==40 and ex['full_trace_pairs']==10 and ex['paired_updates']==11888 and len(lines)==82,'record count')
    check(set(ex['arms'])==set(fr['arms'])==set(s['order']) and len({r['model'] for r in fr['arms'].values()})==20,'models')
    links={};charged=cpu=wall=peak=0.;bytes_=steps=0
    for j,name in enumerate(s['order']):
        k,t,v=name.split('-',2);plan=s['plans'][k+'-'+t];a=ex['arms'][name];done=fr['arms'][name];clock=a['clock'];rs=a['records'];init=s['initial'][t]
        body=dict(protocol=LOCK,arm=name,fit=s['folds'][int(k)]['methods'][v]['fit_hash'],plan=plan['epoch_digests']);b=sha(json.dumps(body,sort_keys=True,separators=(',',':')).encode())
        check(len(rs)==2 and len(clock)==6 and not a['active'] and [x['step'] for x in rs]==plan['checkpoints'],'states')
        op=lines[1+4*j].split();check(op[:2]==['next',name] and op[2]=='free' and op[4]=='required' and int(op[3])>=int(op[5])==13500000*(56-2*j)+1000000000,'admission')
        used=0.;prev=None
        for i in range(3):
            m=clock[f'{i:04d}.open'];close=clock[f'{i:04d}.closed'];check(m==dict(prior=used,maximum=min(90.,180.-used),binding=b),'time carry')
            check(close['opening']==sha(canon(m)) and 0<=close['elapsed']<=m['maximum'],'receipt');used+=close['elapsed']
            if not i:continue
            r=rs[i-1];check(r['previous']==prev and r['binding']==b and 0<r['seconds']<=close['elapsed'] and 0<r['cpu_s']<math.inf and 0<r['bytes']<=s['checkpoint_cap'],'record link')
            check(0<=r['clipped']<=2*plan['per_epoch'] and 0<=r['mean_ce']<math.inf and r['peak_mib']>0,'training measurement')
            check(lines[1+4*j+i]==f"commit {name} {r['step']} charged {round(used,4)}",'log');prev=sha(canon(r));bytes_+=r['bytes'];cpu+=r['cpu_s'];wall+=r['seconds'];peak=max(peak,r['peak_mib'])
            stream=(r['trace'],r['rng']);check(links.setdefault((k,t,i),stream)==stream,'paired RNG')
        check(done==a['done']==dict(name=name,binding=b,initial=init,steps=plan['steps'],trace=rs[-1]['trace'],model=rs[-1]['model'],history=prev,charged_s=used),'done record')
        check(used==a['charged'] and used<=180 and a['done_sha256']==sha(canon(done)) and lines[4+4*j]=='done '+name+' '+a['done_sha256'],'terminal hash')
        charged+=used;steps+=done['steps']
    check(steps==s['updates']==23776 and bytes_==ex['bytes'] and len(links)==20,'completed inventory');return dict(charged_s=charged,cpu_s=cpu,segment_s=wall,peak_mib=peak,bytes=bytes_)

def outcomes(s,q,a):
    check(q['rows']==a['roots']==N and a['decisions']==4*N and a['strict_argmax'] and a['max_ce_error']<1.e-6,'audit measurements')
    check(s['primary']==q['primary']=='placebo_minus_matched_block' and s['rng']==q['rng']==20270105 and s['draws']==q['draws']==a['draws']==20000 and a['seed_order']==list(SEEDS),'design')
    check(len(q['by_seed'])==2 and len(q['by_fold'])==len(a['patterns'])==5 and set(q['models'])==set(s['order']),'summary')
    totals=[[0,0],[0,0]];acc={v:[] for v in POL}
    for k,patterns in enumerate(a['patterns']):
        n=s['folds'][k]['query_count'];check(sum(patterns.values())==n and all(len(code)==2 and set(code)<=set('0+-') and type(v) is int and v>0 for code,v in patterns.items()),'patterns')
        fixed=lost=0
        for j,seed in enumerate(SEEDS):
            e=[]
            for policy in POL:
                m=q['models'][f'{k}-{seed}-{policy}'];check(m['n']==n and type(m['correct']) is int and 0<=m['correct']<=n and m['accuracy']==m['correct']/n and 0<=m['cross_entropy']<math.inf,'endpoint')
                acc[policy].append(m);e.append(m['correct'])
            f,l=[sum(v for key,v in patterns.items() if key[j]==ch) for ch in '+-'];check(f-l==e[1]-e[0] and f<=min(n-e[0],e[1]) and l<=min(e[0],n-e[1]),'orientation')
            totals[j][0]+=f;totals[j][1]+=l;fixed+=f;lost+=l
        check(q['by_fold'][k]==dict(fold=k,n=n,fixed=fixed,lost=lost,difference=(fixed-lost)/(2*n)),'fold delta')
    diffs=[]
    for j,(f,l) in enumerate(totals):
        diffs.append((f-l)/N);check(q['by_seed'][j]==dict(seed=SEEDS[j],fixed=f,lost=l,difference=diffs[j]),'seed delta')
    for v in POL:
        z=q['pooled'][v];n=sum(x['n'] for x in acc[v]);c=sum(x['correct'] for x in acc[v]);ce=math.fsum(x['cross_entropy']*x['n'] for x in acc[v])/n
        check(z==dict(n=n,correct=c,accuracy=c/n,cross_entropy=ce) and n==2*N,'pooled')
    check(near(q['mean'],statistics.mean(diffs)) and near(q['sd'],statistics.stdev(diffs)) and near(q['mean_ce_change'],q['pooled']['placebo']['cross_entropy']-q['pooled']['matched_block']['cross_entropy']),'primary effect')
    check(-1<=q['interval'][0]<=q['interval'][1]<=1,'quantiles')

def strata(q,v):
    check(v['audit']==AUDIT and v['rosters_reconstructed']==10 and v['roots_with_any_span']==5774 and set(v['bands'])==set(LEVELS),'strata inventory');cells=list(v['bands'].values());check(sum(x['n'] for x in cells)==N,'stratum counts')
    for j,s in enumerate(SEEDS):
        for x in cells:
            c=x['results'][str(s)];n=x['n'];u=c['retained'];b=c['blocked'];f,l=c['fixed'],c['lost'];check(u-b==f-l and 0<=f<=min(n-b,u) and 0<=l<=min(b,n-u),'within stratum')
        for label,pol in [('retained','placebo'),('blocked','matched_block')]:
            check(sum(x['results'][str(s)][label] for x in cells)==sum(q['models'][f'{k}-{s}-{pol}']['correct'] for k in range(5)),'stratum reconciliation')
        for label in ['fixed','lost']:check(sum(x['results'][str(s)][label] for x in cells)==q['by_seed'][j][label],'changed decisions')

def discrete(patterns):
    # Supplemental numerical check: convolve each fold's empirical per-root change law n_fold times.
    mass=[1.];origin=0;n=0;pruned=0.
    for hist in patterns:
        m=sum(hist.values());counts={};n+=m
        for key,t in hist.items():
            d=key.count('+')-key.count('-');counts[d]=counts.get(d,0)+t
        lo=min(counts);width=max(counts)-lo;weights=[(k-lo,v/m) for k,v in sorted(counts.items())]
        for _ in range(m):
            z=[0.]*(len(mass)+width);origin+=lo
            for shift,p in weights:
                for j,b in enumerate(mass):z[j+shift]+=p*b
            first=0;last=len(z)
            while first+1<last and z[first]<1e-20:pruned+=z[first];first+=1
            while last>first+1 and z[last-1]<1e-20:last-=1;pruned+=z[last]
            origin+=first;mass=z[first:last]
    check(pruned<1e-11 and abs(math.fsum(mass)-1.)<1e-10,'mass');cdf=list(itertools.accumulate(mass))
    return [(origin+next(i for i,b in enumerate(cdf) if b>=v))/(2*n) for v in (.025,.975)]

def verify(base=BASE,protocol=None,prior=None):
    f=lambda k:base/(k+'.json');s,fr,a,q,rc,m,ex,old,z=[read(f(k)) for k in ('protocol','freeze','audit','report','receipt','marker','execution','prior-audit','strata')]
    check(h(f('protocol'))==LOCK==fr['protocol']==a['protocol']==q['protocol']==m['protocol']==ex['protocol'],'protocol')
    check(h(f('freeze'))==a['freeze']==q['freeze']==m['freeze'] and h(f('report'))==rc['report']==a['report'] and h(f('receipt'))==a['receipt'] and h(f('marker'))==rc['marker'] and h(f('audit'))==AUDIT,'receipt links')
    check(h(f('execution'))==EXEC and h(f('prior-audit'))==s['prior'] and s['prior_source']==old['source'],'prior audit')
    if protocol:check(h(protocol)==LOCK,'prior protocol')
    if prior:check(h(prior)==s['prior'],'external sparse report')
    check(all(u['original_dev_opened'] is False and u['original_test_opened'] is False for u in (s,q,fr,m)) and fr['nominee']==s['nominee']=='unchanged seed201','scope')
    check(m['folds']==[x['query_indices'] for x in s['folds']] and set(rc['caches'])==set(s['order']) and len(set(rc['caches'].values()))==20,'evaluation inventory')
    roster(s,old);cost=training(s,fr,ex,(base/'training.log').read_text().splitlines());outcomes(s,q,a);strata(q,z);return q,a,cost

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path);p.add_argument('--prior',type=Path);q,a,t=verify(**vars(p.parse_args()));print('Verified 10 exact fit memberships, 20 models, 40 states, 60 reservations, and 24,188 summarized training-root decisions.')
    print('Internal exposure effect, pp:',round(q['mean']*100,5),'seeded:',[round(v*100,5) for v in q['interval']],'empirical convolution:',[round(v*100,5) for v in discrete(a['patterns'])]);print(t)

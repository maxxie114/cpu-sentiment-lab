"""Check the nested target and training records; outcome accounting adapted from PR59."""
from pathlib import Path
import hashlib,math,json,argparse,itertools
from verify_nested_lock import h,read,need,verify,external,PIN

HERE=Path(__file__).resolve().parent;EVIDENCE=HERE/'evidence'
PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'));SEEDS=('601','607')
TARGETS='cc2ff2d52e33030b5bf10b7938362c7b20b9f7e0a704e0fc5f281e1a16d62d44'

def sha(obj,compact=False):
    if compact:msg=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
    else:msg=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n'
    return hashlib.sha256(msg.encode()).hexdigest()

def ishash(t):return type(t) is str and len(t)==64 and set(t)<=set('0123456789abcdef')
def close(x,y):return math.isclose(x,y,abs_tol=1e-13,rel_tol=1e-13)

def teachers(s,t,lines):
    groups=s['structure']['components'];ctrl=s['structure']['rotation'];z=t['summary'];need(t['protocol']==PIN and len(t['parts'])==5 and z['n']==groups['rows']==sum(r['query'] for r in t['parts']),'target coverage')
    need(0<=t['probability_error']<1e-13 and set(z['digests'])=={'aligned','rotated'} and all(ishash(key) for key in z['digests'].values()) and len(set(z['digests'].values()))==2,'target digests')
    need(z['pass_variation'] is True and z['groups']==ctrl['groups'] and z['n']*.8<=z['changed']<=ctrl['movable'] and .03<z['mean_abs_change']<=1,'variation')
    need(len(lines)==8 and lines[-2]=='targets '+TARGETS+' True','inner log')
    for k,m in enumerate(t['parts']):
        need(m['protocol']==PIN and all(m[x]==y for x,y in groups['folds'][k].items()) and m['fit']+m['query']==z['n'],'teacher roster')
        need(lines[k+1]==f"inner {k} {m['fit']} {m['query']} {round(m['wall_s'],4)}" and m['width']>0 and m['unknown']>=0 and all(ishash(m[name]) for name in ('primary','alternate','vocab','scale')),'teacher record')
        p=m['numerics'];a=p['newton'];b=p['lbfgs'];need(0<=a['gradient']<1e-7 and 0<=a['objective']<math.inf and abs(a['objective']-b['objective'])<1e-6 and ishash(p['coefficient_commitment']),'inner solver')
        need(close(p['margin_bound'],math.sqrt(2)*a['gradient']/.25) and p['min_abs_margin']>p['margin_bound']>=0 and 0<=p['max_margin_gap']<1e-4,'margin check')
    return dict(teacher_s=sum(v['wall_s'] for v in t['parts']),teacher_cpu=sum(v['cpu_s'] for v in t['parts']),peak_inner_mib=max(v['peak_mib'] for v in t['parts']),max_gap=max(v['numerics']['max_margin_gap'] for v in t['parts']))

def histories(s,ex,fr,lines,targets):
    need(fr['protocol']==ex['protocol']==PIN and sha(ex)==fr['execution'] and fr['targets']==ex['targets']==sha(targets)==TARGETS,'freeze binding')
    need(set(s['order'])==set(fr['models'])==set(ex['arms']) and len(set(fr['models'].values())|{w['model'] for w in s['controls'].values()})==6,'models')
    spent=wall=cpu=peak=0.;steps=total=0;payloads=set();opens=closed=0;streams=set();need(len(lines)==18 and lines[0].endswith('UTC 2026') and lines[-1].endswith('UTC 2026'),'log length')
    for j,name in enumerate(s['order']):
        k,v=name.split('-');plan=s['plans'][k];z=ex['arms'][name];clock=z['ledger'];q=z['done'];old=s['controls'][k];mid=z['midpoint']
        binding=sha(dict(protocol=PIN,targets=TARGETS,arm=name,slots=s['sample']['methods']['matched_block']['ordered_hash'],probability=targets['summary']['digests'][v],schedule=plan['epoch_digests']),True)
        need(len(z['records'])==1 and len(clock)==6,'terminal only');r=z['records'][0];need([mid['step'],r['step']]==plan['checkpoints'] and r['previous'] is None,'trace times')
        row=lines[1+4*j].split();need(row[:2]==['next',name] and int(row[2])>=int(row[3])==1079500000-13500000*j,'space')
        used=0.
        for i in range(3):
            op=clock[f'{i:04d}.open'];cl=clock[f'{i:04d}.closed'];need(op==dict(binding=binding,prior=used,maximum=min(90.,180.-used)) and 0<=cl['elapsed']<=op['maximum'] and cl['opening']==sha(op),'reservation');used+=cl['elapsed'];opens+=1;closed+=1
            if i==0:continue
            t=mid if i==1 else r;kind='trace' if i==1 else 'commit';length=t['wall_s' if i==1 else 'seconds'];need(t['binding']==binding and all(ishash(t[l]) for l in ('model','trace','rng','stats')),'arm trace')
            need(old['prefixes'][i-1]=={key:t[key] for key in ('step','trace','rng')},'control stream')
            need(0<length<=cl['elapsed'] and 0<t['cpu_s']<math.inf and 0<t['peak_mib']<4096,'finite training record')
            need(lines[1+4*j+i]==f"{kind} {name} {t['step']} {round(used,6)}",'log commitment');peak=max(peak,t['peak_mib']);cpu+=t['cpu_s'];wall+=length
        need(0<r['bytes']<=s['state_cap'] and 0<=r['clipped']<=594 and 0<=r['mean_ce']<math.inf and 0<=z['mean_soft_ce']<math.inf and ishash(r['payload']),'state');payloads.add(r['payload']);total+=r['bytes']
        need(ishash(mid['soft']) and ishash(q['soft']) and q['soft']!=mid['soft'],'soft label record');streams.add(q['soft'])
        need(q==dict(name=name,binding=binding,initial=s['initial'][k],steps=plan['steps'],trace=r['trace'],soft=q['soft'],model=fr['models'][name],history=sha(r),midpoint=sha(mid),charged_s=used) and q['model']==r['model'] and used<=s['cap'],'completion')
        need(sha(q)==z['done_hash'] and lines[4+4*j]=='done '+name+' '+sha(q),'completion hash');steps+=q['steps'];spent+=used
    need(len(payloads)==len(streams)==4 and steps==s['updates']==4752 and opens==closed==12,'terminal status');return dict(steps=steps,states=len(payloads),bytes=total,charges=spent,segment_s=wall,cpu_s=cpu,peak_mib=peak,closures=closed)

def links(s,ex,fr,m,rc,q,a,prior):
    need(all(t['protocol']==PIN for t in (ex,fr,m,q,a)) and all(t['original_test_opened'] is False and t['original_dev_opened'] is False for t in (s,fr,m,q,prior)) and s['scope']==q['scope'],'scope')
    need(m['query_indices']==s['sample']['query_indices'] and m['prior_caches']=={k:t['cache'] for k,t in s['controls'].items()},'control cache identity')
    need(sha(fr)==a['freeze']==q['freeze']==m['freeze'] and sha(m)==rc['marker'] and sha(q)==a['report']==rc['report'] and sha(rc)==a['receipt'],'historical chain')
    need(set(rc['caches'])==set(s['order']) and len(set(rc['caches'].values()))==4 and all(ishash(hh) for hh in rc['caches'].values()),'cache seals')
    need(prior['protocol']==s['parent']['protocol'] and prior['freeze']==s['parent']['freeze'],'prior evidence')

def outcomes(s,q,a,prior):
    n=s['sample']['query_count'];need(n==a['roots']==q['roots']==1175 and a['decisions']==7050 and a['new_decisions']==4700 and a['cached_decisions']==2350,'decision count')
    need(s['primary']==q['primary']=='aligned_minus_rotated' and q['rng']==20270109 and q['draws']==a['draws']==20000 and 0<=a['max_abs_ce_error']<1e-12,'audit controls')
    need(set(q['pooled'])=={'aligned','rotated','uniform'} and set(q['models'])=={k+'-'+v for k in SEEDS for v in q['pooled']},'endpoint inventory')
    for v,t in q['pooled'].items():
        z=[q['models'][k+'-'+v] for k in SEEDS]
        for k,r in zip(SEEDS,z):
            need(r['n']==n and type(r['correct']) is int and 0<=r['correct']<=n and r['accuracy']==r['correct']/n and 0<=r['ce']<math.inf,'endpoint value')
            if v=='uniform':
                ref=prior['models'][s['controls'][k]['name']];need(r['correct']==ref['correct'] and ref['n']==n and abs(r['ce']-ref['cross_entropy'])<1e-6,'unweighted comparison')
        need(t['n']==2*n and t['correct']==sum(r['correct'] for r in z) and t['accuracy']==t['correct']/(2*n) and close(t['ce'],math.fsum(r['ce'] for r in z)/2),'pooled')
    need(set(q['contrasts'])==set(a['patterns'])=={l+'_minus_'+r for l,r in PAIRS},'contrasts')
    for left,right in PAIRS:
        label=left+'_minus_'+right;d=q['contrasts'][label];patterns=a['patterns'][label];need(sum(patterns.values())==n and all(len(k)==2 and set(k)<=set('0+-') and type(num) is int and num>0 for k,num in patterns.items()),'patterns')
        fixed=lost=0
        for j,k in enumerate(SEEDS):
            b,c=[q['models'][k+'-'+v]['correct'] for v in (left,right)];f,l=[sum(number for key,number in patterns.items() if key[j]==val) for val in '+-']
            need(f-l==b-c and f<=min(b,n-c) and l<=min(n-b,c) and d['seeds'][k]==dict(fixed=f,lost=l,difference=(b-c)/n),'switches');fixed+=f;lost+=l
        need((d['n'],d['fixed'],d['lost'])==(2*n,fixed,lost) and d['difference']==(fixed-lost)/(2*n) and close(d['ce_change'],q['pooled'][left]['ce']-q['pooled'][right]['ce']),'effect')
        need(len(d['interval'])==2 and -1<=d['interval'][0]<=d['interval'][1]<=1,'interval')
    u=q['models'];p=q['pooled'];baseline=('uniform','rotated')
    gate=dict(strict_both_starts=all(u[k+'-aligned']['correct']>max(u[k+'-'+v]['correct'] for v in baseline) for k in SEEDS),net_both=p['aligned']['correct']-max(p[v]['correct'] for v in baseline)>=24,log_loss_both=p['aligned']['ce']<=min(p[v]['ce'] for v in baseline))
    need(q['gate']==a['verified_gate']==gate and q['consider_replication'] is all(gate.values()),'decision')

def convolve(hist):
    """Supplemental numerical conditional percentiles from anonymous per-root joint counts."""
    n=sum(hist.values());p=[0.]*5
    for k,m in hist.items():p[2+k.count('+')-k.count('-')]+=m/n
    values=[1.];off=0;discard=0.
    for _ in range(n):
        z=[0.]*(len(values)+4);off-=2
        for i,m in enumerate(p):
            if m:
                for j,x in enumerate(values):z[i+j]+=x*m
        a=0;b=len(z)
        while a+1<b and z[a]<1e-20:discard+=z[a];a+=1
        while b>a+1 and z[b-1]<1e-20:discard+=z[b-1];b-=1
        values=z[a:b];off+=a
    need(discard<1e-11 and abs(math.fsum(values)-1)<1e-10,'empirical mass');cdf=list(itertools.accumulate(values))
    return [(off+next(j for j,x in enumerate(cdf) if x>=v))/(2*n) for v in (.025,.975)]

def run(protocol=None,previous=None,sparse=None,family=None,lexical=None):
    path=HERE/'protocol.json';s=read(path);need(h(path)==PIN,'local protocol');verify(s)
    if protocol:need(h(protocol)==PIN,'external pre-fit record')
    if sparse:need(previous,'--sparse requires --previous')
    external(s,previous,sparse,family,lexical)
    need(h(EVIDENCE/'previous-report.json')==s['parent']['report'],'old report');objs=[read(EVIDENCE/(k+'.json')) for k in ('execution','freeze','marker','receipt','report','audit','previous-report')];ex,fr,m,rc,q,a,prior=objs
    need(h(EVIDENCE/'audit.json')==FINAL_AUDIT,'terminal audit');links(s,*objs);targets=read(EVIDENCE/'targets.json');need(h(EVIDENCE/'targets.json')==TARGETS,'target seal');cost=teachers(s,targets,(EVIDENCE/'targets.log').read_text().splitlines());cost.update(histories(s,ex,fr,(EVIDENCE/'training.log').read_text().splitlines(),targets));outcomes(s,q,a,prior)
    return cost,q,a

FINAL_AUDIT='fa3ad08ba837db4b0300c06807870abfc8959c609152cc87a8b79fbe4d4f486b'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('protocol','previous','sparse','family','lexical'):p.add_argument('--'+k,type=Path)
    cost,q,a=run(**vars(p.parse_args()));print('Verified training-only histories:',cost)
    for name,t in q['contrasts'].items():
        alt=convolve(a['patterns'][name]);print(name,'net:',t['fixed']-t['lost'],'pp:',round(100*t['difference'],5),'draws:',[round(100*v,5) for v in t['interval']],'convolution:',[round(100*v,5) for v in alt]);need(max(abs(x-y) for x,y in zip(alt,t['interval']))<=.003,'quantile check')
    print('7,050 training-root decisions; consider replication:',q['consider_replication'])

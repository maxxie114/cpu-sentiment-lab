"""Adapted from PR59: verify public evidence links, control equivalence, time debits and outcome arithmetic."""
from pathlib import Path
import hashlib,math,json,argparse,itertools
from verify_basis_lock import h,read,need,verify,external,PIN

HERE=Path(__file__).resolve().parent;EVIDENCE=HERE/'evidence'
PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'));SEEDS=('601','607')

def sha(obj,compact=False):
    if compact:msg=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
    else:msg=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n'
    return hashlib.sha256(msg.encode()).hexdigest()

def ishash(t):return type(t) is str and len(t)==64 and set(t)<=set('0123456789abcdef')
def close(x,y):return math.isclose(x,y,abs_tol=1e-13,rel_tol=1e-13)

def histories(s,ex,fr,lines):
    need(fr['protocol']==ex['protocol']==PIN and sha(ex)==fr['execution'],'freeze binding')
    need(set(s['order'])==set(fr['models'])==set(ex['arms']) and len(set(fr['models'].values())|{w['model'] for w in s['controls'].values()})==6,'models')
    spent=wall=cpu=peak=0.;steps=slots=total=0;payloads=set();seen=set();opens=closed=0
    need(len(lines)==18 and lines[0].endswith('UTC 2026') and lines[-1].endswith('UTC 2026'),'log length')
    for j,name in enumerate(s['order']):
        k,v=name.split('-');plan=s['plans'][k];z=ex['arms'][name];r=z['records'];clock=z['ledger'];q=z['done'];old=s['controls'][k]
        bind=sha(dict(protocol=PIN,name=name,slots=s['sample']['methods']['matched_block']['ordered_hash'],basis=s['basis']['basis_digests'][v],schedule=plan['epoch_digests']),True)
        need(len(r)==2 and [u['step'] for u in r]==plan['checkpoints'] and len(clock)==6,'state count')
        row=lines[1+4*j].split();need(row[:2]==['next',name] and int(row[2])>=int(row[3])==1177000000-27000000*j,'space')
        used=0.;prev=None
        for i in range(3):
            op=clock[f'{i:04d}.open'];cl=clock[f'{i:04d}.closed'];need(op==dict(binding=bind,prior=used,maximum=min(90.,180.-used)) and 0<=cl['elapsed']<=op['maximum'] and cl['opening']==sha(op),'reservation');used+=cl['elapsed'];opens+=1;closed+=1
            if i==0:continue
            t=r[i-1];need(t['previous']==prev and t['binding']==bind and 0<t['bytes']<=s['state_cap'] and all(ishash(t[l]) for l in ('model','payload','trace','rng','stats')),'state link');payloads.add(t['payload']);prev=sha(t)
            need(old['prefixes'][i-1]=={key:t[key] for key in ('step','trace','rng')},'control stream')
            need(0<t['seconds']<=cl['elapsed'] and 0<t['cpu_s']<math.inf and 0<t['peak_mib']<4096 and 0<=t['clipped']<=594 and 0<=t['mean_ce']<math.inf,'finite training record')
            need(lines[1+4*j+i]==f"commit {name} {t['step']} {round(used,6)}",'log commitment');peak=max(peak,t['peak_mib']);cpu+=t['cpu_s'];wall+=t['seconds'];total+=t['bytes'];slots+=1
        need(q==dict(name=name,binding=bind,initial=s['initial'][k],steps=plan['steps'],trace=r[-1]['trace'],model=r[-1]['model'],history=prev,charged_s=used) and q['model']==r[-1]['model'] and used<=s['cap'],'completion')
        fold=z['merge'];need(ishash(fold['folded']) and fold['folded']==fr['models'][name] and fold['folded']!=q['model'] and fold['parameters']==s['parameters'] and fold['rows']==30522,'folded model')
        need(0<=fold['max_abs_error']<=1e-5 and 0<fold['update_l2']<math.inf and 0<fold['shared_l2']<math.inf,'fold precision')
        need(sha(q)==z['done_hash'] and lines[4+4*j]=='done '+name+' '+sha(q),'completion hash');steps+=q['steps'];spent+=used
    need(len(payloads)==slots==8 and steps==s['updates']==4752 and opens==closed==12,'terminal status');return dict(steps=steps,states=slots,bytes=total,charges=spent,segment_s=wall,cpu_s=cpu,peak_mib=peak,closures=closed)

def links(s,ex,fr,m,rc,q,a,prior):
    need(all(t['protocol']==PIN for t in (ex,fr,m,q,a)) and all(t['original_test_opened'] is False and t['original_dev_opened'] is False for t in (s,fr,m,q,prior)) and s['scope']==q['scope'] and s['teacher_supervision'] is True,'scope')
    need(m['query_indices']==s['sample']['query_indices'] and m['prior_caches']=={k:t['cache'] for k,t in s['controls'].items()},'control cache identity')
    need(sha(fr)==a['freeze']==q['freeze']==m['freeze'] and sha(m)==rc['marker'] and sha(q)==a['report']==rc['report'] and sha(rc)==a['receipt'],'historical chain')
    need(set(rc['caches'])==set(s['order']) and len(set(rc['caches'].values()))==4 and all(ishash(hh) for hh in rc['caches'].values()),'cache seals')
    need(prior['protocol']==s['parent']['protocol'] and prior['freeze']==s['parent']['freeze'],'prior evidence')

def outcomes(s,q,a,prior):
    n=s['sample']['query_count'];need(n==a['roots']==q['roots']==1175 and a['decisions']==7050 and a['new_decisions']==4700 and a['cached_decisions']==2350,'decision count')
    need(s['primary']==q['primary']=='aligned_minus_rotated' and q['rng']==20270107 and q['draws']==a['draws']==20000 and 0<=a['max_abs_ce_error']<1e-12,'audit controls')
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
    gate=dict(strict_both_starts=all(u[k+'-aligned']['correct']>max(u[k+'-'+v]['correct'] for v in baseline) for k in SEEDS),net_both=p['aligned']['correct']-max(p[v]['correct'] for v in baseline)>=47,log_loss_both=p['aligned']['ce']<min(p[v]['ce'] for v in baseline))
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

def coverage(s,q,z):
    need(z['post_hoc'] is True and z['audit']==FINAL_AUDIT and z['counts']==s['basis']['counts'],'coverage history')
    groups=z['groups'];need(set(groups)=={'missing','covered'} and sum(x['roots'] for x in groups.values())==q['roots'] and min(x['roots'] for x in groups.values())>=30,'coverage sizes')
    for group in groups.values():
        n=group['roots'];need(set(group['models'])==set(q['models']) and set(group['paired'])=={seed+'-'+k for seed in SEEDS for k in q['contrasts']},'slice roster')
        for value in group['models'].values():need(0<=value['correct']<=n and type(value['correct']) is int and 0<=value['sum_ce']<math.inf,'slice data')
        for left,right in PAIRS:
            for seed in SEEDS:
                u,v=[group['models'][seed+'-'+policy]['correct'] for policy in (left,right)];row=group['paired'][seed+'-'+left+'_minus_'+right];a,b=row['fixed'],row['lost'];need(a-b==u-v and 0<=a<=min(u,n-v) and 0<=b<=min(v,n-u),'slice switches')
    for name,ref in q['models'].items():
        totals=[z['models'][name] for z in groups.values()];need(sum(t['correct'] for t in totals)==ref['correct'] and close(sum(t['sum_ce'] for t in totals)/q['roots'],ref['ce']),'slice total')
    for name,t in q['contrasts'].items():
        for seed in SEEDS:
            for key in ('fixed','lost'):need(sum(w['paired'][seed+'-'+name][key] for w in groups.values())==t['seeds'][seed][key],'overall switches')

def run(protocol=None,previous=None,sparse=None,family=None):
    path=HERE/'protocol.json';s=read(path);need(h(path)==PIN,'local protocol');verify(s)
    if protocol:need(h(protocol)==PIN,'external pre-fit record')
    if sparse:need(previous,'--sparse requires --previous')
    external(s,previous,sparse,family)
    need(h(EVIDENCE/'previous-report.json')==s['parent']['report'],'old report');objs=[read(EVIDENCE/(k+'.json')) for k in ('execution','freeze','marker','receipt','report','audit','previous-report')];ex,fr,m,rc,q,a,prior=objs
    need(h(EVIDENCE/'audit.json')==FINAL_AUDIT,'terminal audit');links(s,*objs);cost=histories(s,ex,fr,(EVIDENCE/'training.log').read_text().splitlines());outcomes(s,q,a,prior)
    p=EVIDENCE/'coverage.json';need(h(p)=='b1fa128e2bb01da7ad020fdc1c12875e1c96f17f3089a6949bc7b7f286218fc5','coverage binding');z=read(p)
    need(h(HERE/'COVERAGE.md')==z['plan'] and h(HERE/'coverage_audit.py')==z['source'],'coverage inputs');coverage(s,q,z)
    return cost,q,a

FINAL_AUDIT='9aa3f041568f954ff9c52400b6fcb492c94d05624f703a0b54c80937afbc50c0'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('protocol','previous','sparse','family'):p.add_argument('--'+k,type=Path)
    cost,q,a=run(**vars(p.parse_args()));print('Verified training-only histories:',cost)
    for name,t in q['contrasts'].items():
        alt=convolve(a['patterns'][name]);print(name,'net:',t['fixed']-t['lost'],'pp:',round(100*t['difference'],5),'draws:',[round(100*v,5) for v in t['interval']],'convolution:',[round(100*v,5) for v in alt]);need(max(abs(x-y) for x,y in zip(alt,t['interval']))<=.003,'quantile check')
    print('7,050 training-root decisions; consider replication:',q['consider_replication'])

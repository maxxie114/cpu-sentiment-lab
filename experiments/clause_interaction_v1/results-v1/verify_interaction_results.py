"""Validate public aggregate evidence without accessing any dataset or model."""
from pathlib import Path
import argparse,json,hashlib,math,statistics,itertools
from cue_counts import NAMES,AUDIT,check
BASE=Path(__file__).resolve().parent/'evidence'
PIN='15fac3c773c01132a048ddd880e8c17944cdcc8de568df82835ac831a5fc80f4'
SEEDS=(557,563);N=872

def sha(b):return hashlib.sha256(b).hexdigest()
def h(f):return sha(f.read_bytes())
def r(f):return json.loads(f.read_bytes())
def encode(v):return (json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def close(x,y):return math.isclose(x,y,rel_tol=0,abs_tol=1.e-13)

def arm(name,s,info,done):
    expected=sha(json.dumps(dict(protocol=PIN,name=name,plan=s['schedules'][name[:3]],parent=s['parent_model']),sort_keys=True,separators=(',',':')).encode());clock=info['clock'];prev=None;total=0.;ledger=[];cumulative=[]
    check(len(clock)==12,'six receipts')
    for j in range(6):
        op=clock[f'{j:04d}.open'];cl=clock[f'{j:04d}.closed'];dt=cl['elapsed']
        check(op==dict(prior=total,binding=expected,max_s=min(105.,360.-total)) and op['max_s']>3,'ledger carry')
        check(cl['opening']==sha(encode(op)) and 0<=dt<=op['max_s'],'receipt');total+=dt;ledger.append(dt);cumulative.append(total)
    rows=info['records'];check([q['step'] for q in rows]==s['checkpoints']==[71,142,213,284],'boundaries')
    lines=[]
    for i,q in enumerate(rows,1):
        check(q['binding']==expected and q['previous']==prev and 0<q['seconds']<=ledger[i] and 0<q['process_cpu_s']<math.inf and 0<q['peak_mib']<math.inf,'chain')
        check(0<=q['clipped']<=71 and 0<=q['root_ce']<math.inf and 0<=q['synthetic_mse']<math.inf,'training')
        prev=sha(encode(q));lines.append(f"committed {name} {q['step']} charged_s {round(cumulative[i],3)}")
    check(done==info['done'] and done['binding']==expected and done['history']==prev and done['trace']==rows[-1]['trace'] and done['rng']==rows[-1]['rng'] and done['steps']==284,'terminal')
    check(sha(encode(done))==info['done_sha256'] and done['charged_s']==info['accounted_s']==total<=360,'charges')
    return lines+[f"complete {name} {info['done_sha256']} {round(total,3)}"]

def diagnostics(report,audit):
    q=report['diagnostic'];check(set(q)==set(audit['reserved'])==set(NAMES) and audit['distinct_synthetic_vectors']==6*284*4,'reserved set')
    for name,u in q.items():
        v=audit['reserved'][name];check(v['scalar_response_pairs']==u['n']==284 and v['logit_vectors']==2272 and v['counts_match'] and 0<=v['largest_abs_summary_error']<=1e-12,'scalar check')
        check(u['teacher']==q['parent']['teacher'],'teacher')
        for mode in ['teacher','student']:
            entry=u[mode];b,x,i=[entry[k] for k in ('but','although','interaction')]
            for t in (b,x,i):check(sum(t[z] for z in ('positive','zero','negative'))==284 and -1<=t['mean']<=1 and -1<=t['median']<=1,'direction')
            check(close((b['mean']-x['mean'])/2,i['mean']) and max(0,b['positive']+x['negative']-284)<=entry['both_expected']<=min(b['positive'],x['negative'],i['positive']),'interaction')
        c=u['contrast'];gap=u['teacher']['interaction']['mean']-u['student']['interaction']['mean']
        check(close(c['mean'],gap) and abs(gap)<=c['mean_abs_difference']+1e-12<=2.00001,'response difference')

def contrast(name,report,audit,cues):
    c=report['contrasts'][name];hist=audit['patterns'][name];e=report['endpoints'];left,right=name.split('_minus_');ds=[];loss=[]
    check(len(c['pairs'])==2 and sum(hist.values())==N and all(len(k)==2 and set(k)<=set('0+-') and type(v) is int and v>0 for k,v in hist.items()),'patterns')
    for i,s in enumerate(SEEDS):
        k=f'{s}-{left}';l='parent' if right=='parent' else f'{s}-{right}';a,b=e[k],e[l];fixed,lost=[sum(v for pattern,v in hist.items() if pattern[i]==char) for char in '+-']
        check(a['correct']-b['correct']==fixed-lost and fixed<=min(a['correct'],N-b['correct']) and lost<=min(b['correct'],N-a['correct']),'paired totals')
        for g in cues.values():
            changes=g['contrasts'][name][i];check(g['correct'][k]-g['correct'][l]==changes['fixed']-changes['lost'],'stratum')
        for metric,number in [('fixed',fixed),('lost',lost)]:check(sum(v['contrasts'][name][i][metric] for v in cues.values())==number,'cue changes')
        ds.append((fixed-lost)/N);loss.append(a['cross_entropy']-b['cross_entropy']);check(c['pairs'][i]==dict(seed=s,fixed=fixed,lost=lost,delta=ds[-1],ce_change=loss[-1]),'counts')
    check(close(c['mean'],statistics.mean(ds)) and close(c['sample_sd'],statistics.stdev(ds)) and close(c['mean_ce_change'],statistics.mean(loss)),'means')
    lo,hi=c['interval'];check(-1<=lo<=hi<=1,'interval')

def quantiles(hist):
    n=sum(hist.values());probs={}
    for k,v in hist.items():
        z=k.count('+')-k.count('-');probs[z]=probs.get(z,0.)+v/n
    low=min(probs);width=max(probs)-low;mass=[1.]
    for _ in range(n):
        out=[0.]*(len(mass)+width)
        for z,q in probs.items():
            for j,b in enumerate(mass):out[j+z-low]+=q*b
        mass=out
    check(abs(math.fsum(mass)-1)<1e-10,'bootstrap mass');cdf=list(itertools.accumulate(mass));return [(next(j for j,z in enumerate(cdf) if z>=p)+low*n)/(2*n) for p in (.025,.975)]

def verify(base=BASE,protocol=None,screen=None):
    f=lambda k:base/(k+'.json');s,fr,ex,pr,marker,rc,q,a,c=[r(f(k)) for k in ('protocol','freeze','execution','parent-report','marker','receipt','report','audit','cues')]
    check(h(f('protocol'))==PIN==fr['protocol']==marker['protocol']==q['protocol']==a['protocol'],'protocol')
    if protocol:check(h(protocol)==PIN,'external protocol')
    if screen:check(h(screen/'audit.json')==s['screen_audit'] and h(screen/'protocol.json')==s['screen'] and h(screen/'receipt.json')==s['screen_receipt'],'earlier screen')
    check(h(f('audit'))==AUDIT==c['audit'] and h(f('receipt'))==a['receipt'] and h(f('report'))==a['report']==rc['report'] and h(f('marker'))==rc['marker'],'audit pins')
    check(h(f('freeze'))==a['freeze']==marker['freeze']==q['freeze'] and marker['rows']==s['rows'] and marker['ordered_inputs']==s['ordered_inputs'] and marker['parent']==s['parent_prediction'] and marker['reserved']==s['reserved_digest'],'row identity')
    check(all(x['original_test_opened'] is False for x in [pr,fr,marker,q,s]) and s['nominee']==q['nominee']==fr['nominee']=='unchanged seed201','sealed')
    check(h(f('parent-report'))==s['parent_report'] and pr['freeze_sha256']==s['parent_freeze'],'prior');old=pr['results'][s['anchor']]
    check(old['dev_rows_sha256']==s['rows'] and old['model_sha256']==s['parent_model'] and q['endpoints']['parent']=={k:old[k] for k in ('n','correct','accuracy','cross_entropy')},'parent values')
    check(set(s['order'])==set(fr['arms'])==set(ex)==set(rc['caches'])==set(NAMES)-{'parent'} and set(rc['responses'])==set(NAMES)|{'teacher'},'inventory')
    check(len({x['endpoint'] for x in fr['arms'].values()})==4 and s['parent_model'] not in {x['endpoint'] for x in fr['arms'].values()},'duplicate endpoint')
    lines=[]
    for k in s['order']:lines.extend(arm(k,s,ex[k],fr['arms'][k]))
    check((base/'fit.log').read_text().splitlines()[1:-1]==lines,'fit log')
    for seed in SEEDS:
        for x,y in zip(ex[f'{seed}-true']['records'],ex[f'{seed}-null']['records']):check(x['trace']==y['trace'] and x['rng']==y['rng'],'paired schedule')
    check(q['n']==N and a['checked']==4360 and a['new']==3488 and a['reused']==872 and 0<=a['max_ce_error']<1e-6 and q['draws']==a['draws']==s['draws']==20000 and q['rng']==s['rng']==20270103,'scope')
    check(s['primary']==q['primary']=='true_minus_null' and set(s['contrasts'])==set(q['contrasts'])==set(a['patterns']),'contrasts')
    diagnostics(q,a);groups=c['groups'];check(set(groups)=={'either','neither'} and sum(v['n'] for v in groups.values())==N and set(q['endpoints'])==set(NAMES),'strata')
    for k,t in q['endpoints'].items():
        check(t['n']==N and 0<=t['correct']<=N and t['accuracy']==t['correct']/N and 0<=t['cross_entropy']<math.inf and sum(z['correct'][k] for z in groups.values())==t['correct'],'endpoint')
    for k in q['contrasts']:contrast(k,q,a,groups)
    return q,a

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path);p.add_argument('--screen',type=Path);report,audit=verify(**vars(p.parse_args()));print('16 records, 24 closed reservations, 4,360 summarized dev decisions and 6,816 synthetic vectors verified.')
    for k,q in report['contrasts'].items():print(k,round(100*q['mean'],4),'pp, seeded',[round(100*x,4) for x in q['interval']],'empirical convolution',[round(100*x,4) for x in quantiles(audit['patterns'][k])])

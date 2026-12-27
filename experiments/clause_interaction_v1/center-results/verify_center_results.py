"""Public, offline arithmetic and record-link checks for the parent-centering comparison."""
import argparse,hashlib,json,math,statistics,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'evidence'
PROTOCOL='c39207a90839885cf1cbf78c9ec7102883e0786b1cbdad9c777ac81d5427b431'
AUDIT='5ee28e141b63a38faf7946b5c1735275f825e4ba68a2687d8a49f3e5e95268de'
N=872;SEEDS=(557,563)

def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def need(ok,msg):
    if not ok:raise ValueError(msg)
def eq(a,b):return math.isclose(a,b,rel_tol=0,abs_tol=1.e-13)

def geometry(s,fr):
    need(set(fr['models'])==set(s['endpoints']) and len(set(fr['models'].values())|set(s['inputs'].values()))==9,'model identity')
    need(s['scale']==.5 and s['step']==284 and set(fr['geometry'])=={'557','563'} and 0<fr['wall_s']<=s['build_cap_s']==120,'construction')
    for k,z in fr['geometry'].items():
        need(z['coordinates']==1797122 and z['token_coordinates']==7813632,'parameter count')
        need(all(0<=z[tag+'_max_error']<=1e-6 for tag in ('contrast','midpoint','route')),'midpoint or separation')
        target=s['original_squared'][k];need(target>0 and target==z['prior_squared'] and all(math.isclose(x,target,rel_tol=1e-5) for x in (4*z['plus_squared'],4*z['minus_squared'],z['original_difference_squared'])),'distance')

def art(cmp,c,ep,patterns):
    need(sum(patterns.values())==N and all(type(n) is int and n>0 and len(k)==2 and set(k)<=set('0+-') for k,n in patterns.items()),'pattern')
    a,b=cmp.split('_minus_');ds=[];cost=[];need(len(c['pairs'])==2,'pairs')
    for i,s in enumerate(SEEDS):
        left=ep[f'{s}-{a}'];right=ep['parent' if b=='parent' else f'{s}-{b}'];fixed,lost=[sum(v for k,v in patterns.items() if k[i]==f) for f in '+-']
        need(left['correct']-right['correct']==fixed-lost and fixed<=min(left['correct'],N-right['correct']) and lost<=min(right['correct'],N-left['correct']),'counts')
        ds.append((fixed-lost)/N);cost.append(left['cross_entropy']-right['cross_entropy'])
        need(c['pairs'][i]==dict(seed=s,delta=ds[-1],fixed=fixed,lost=lost,ce_change=cost[-1]),'paired values')
    need(eq(c['mean'],statistics.mean(ds)) and eq(c['mean_ce_change'],statistics.mean(cost)) and eq(c['sd'],statistics.stdev(ds)),'mean or SD')
    l,u=c['interval'];need(-1<=l<=u<=1,'bounds')

def distribution(hist):
    n=sum(hist.values());freq={}
    for k,t in hist.items():
        d=k.count('+')-k.count('-');freq[d]=freq.get(d,0)+t/n
    low=min(freq);span=max(freq)-low;mass=[1.]
    for _ in range(n):
        row=[0.]*(len(mass)+span)
        for k,v in freq.items():
            for i,w in enumerate(mass):row[i+k-low]+=w*v
        mass=row
    need(abs(math.fsum(mass)-1)<1e-10,'probability');cdf=list(itertools.accumulate(mass))
    return [(next(i for i,v in enumerate(cdf) if v>=q)+n*low)/(2*n) for q in (.025,.975)]

def diagnostics(q,a):
    z=q['diagnostic'];need(set(z)==set(q['endpoints'])==set(a['synthetic']) and a['new_vectors']==4544 and a['reused_vectors']==6816,'response counts')
    for k,u in z.items():
        w=a['synthetic'][k];need(w['counts_match'] and w['scalar_response_pairs']==284==u['n'] and w['logit_vectors']==2272 and 0<=w['largest_abs_summary_error']<1e-12,'response audit')
        need(u['teacher']==z['parent']['teacher'],'common teacher')
        for mode in ('teacher','student'):
            p=u[mode];b,c,i=[p[t] for t in ('but','although','interaction')];need(eq((b['mean']-c['mean'])/2,i['mean']),'interaction')
            for v in (b,c,i):need(sum(v[n] for n in ['negative','positive','zero'])==284 and -1<=v['mean']<=1 and 0<=v['sd']<=1,'synthetic summaries')
            need(max(0,b['positive']+c['negative']-284)<=p['both_expected']<=min(b['positive'],c['negative'],i['positive']),'direction')
        diff=u['teacher']['interaction']['mean']-u['student']['interaction']['mean'];need(eq(u['contrast']['mean'],diff) and abs(diff)<=u['contrast']['mean_abs_difference']+1e-12<=2+1e-12,'distance')

def gate(q):
    d=q['diagnostic'];e=q['endpoints'];p=e['parent'];arms=['557-plus','563-plus'];checks=dict(both_improve=all(e[k]['correct']>p['correct'] for k in arms),log_loss=sum(e[k]['cross_entropy'] for k in arms)<=2*p['cross_entropy'],
      behavior=sum(d[k]['contrast']['mean_abs_difference'] for k in arms)<2*d['parent']['contrast']['mean_abs_difference'])
    need(q['decision']==dict(checks=checks,continue_direction=all(checks.values())),'stop criteria')

def verify(folder=ROOT,protocol=None,prior=None,previous_geometry=None):
    f=lambda n:folder/(n+'.json');s,fr,q,rc,m,a,old,orcp=[read(f(k)) for k in ('protocol','freeze','report','receipt','marker','audit','parent-report','parent-receipt')]
    need(h(f('protocol'))==PROTOCOL==q['protocol']==fr['protocol']==m['protocol']==a['protocol'],'lock')
    need(h(f('freeze'))==q['freeze']==m['freeze']==a['freeze'] and h(f('marker'))==rc['marker'] and h(f('report'))==rc['report']==a['report'] and h(f('receipt'))==a['receipt'] and h(f('audit'))==AUDIT,'binding')
    need(h(f('parent-report'))==orcp['report']==s['prior']['report']==q['previous'] and h(f('parent-receipt'))==m['previous']==s['prior']['receipt'],'earlier evidence')
    need(m['ordered_inputs']==s['ordered_inputs'] and m['rows']==s['rows'] and m['reserved']==s['reserved_digest'],'ordered inputs')
    if protocol:need(h(protocol)==PROTOCOL,'external protocol')
    if prior:
        for n,k in s['prior'].items():need(h(prior/(n+'.json'))==k,'previous '+n)
        ref=read(prior/'protocol.json');freeze=read(prior/'freeze.json');need(s['parent_prediction']==ref['parent_prediction'] and s['parent_report']==ref['parent_report'],'parent bindings');need(s['inputs']==dict(parent=ref['parent_model'],**{k:v['endpoint'] for k,v in freeze['arms'].items()}),'previous models')
    if previous_geometry:
        need(h(previous_geometry/'geometry.json')==s['geometry'] and h(previous_geometry/'distances.json')==s['distances'],'geometry pins')
        z=read(previous_geometry/'geometry.json');need(z['terminal_rule']['eligible'] and z['pins']['freeze']==s['prior']['freeze'],'measurement gate')
        for i,k in enumerate(('557','563')):need(eq(s['original_squared'][k],z['geometry']['284']['all']['norm'][f'D{i+1}']**2),'preexisting displacement')
    geometry(s,fr);need(set(rc['caches'])==set(s['endpoints'])==set(rc['responses']) and len(rc['caches'])==4,'new set')
    need(all(t['original_test_opened'] is False for t in (s,fr,q,m,old)) and fr['nominee']==q['nominee']==s['nominee']=='unchanged seed201','scope')
    need(s['primary']==q['primary']=='plus_minus_parent' and s['draws']==q['draws']==a['draws']==20000 and s['rng']==q['rng']==20270104 and q['n']==N and q['wall_s']<=s['score_cap_s'],'design')
    need(a['checked']==7848 and a['new']==3488 and a['reused']==4360 and a['recomputed_log_losses']==8 and a['max_abs_ce_error']<1e-6,'audit coverage')
    e=q['endpoints'];need(set(e)==set(s['inputs'])|set(s['endpoints']) and set(old['endpoints'])==set(s['inputs']),'endpoints')
    for k in s['inputs']:need(e[k]==old['endpoints'][k] and q['diagnostic'][k]==old['diagnostic'][k],'changed reference')
    for k,v in e.items():need(type(v['correct']) is int and 0<=v['correct']<=N and v['n']==N and v['accuracy']==v['correct']/N and 0<=v['cross_entropy']<math.inf,'endpoint')
    need(set(q['contrasts'])==set(a['patterns'])==set(s['contrasts']) and len(s['contrasts'])==5,'contrast inventory')
    for k in s['contrasts']:art(k,q['contrasts'][k],e,a['patterns'][k])
    diagnostics(q,a);gate(q);return q,a

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('protocol','prior','previous-geometry'):p.add_argument('--'+k,type=Path)
    q,a=verify(**vars(p.parse_args()));print('Verified four constructions, five references, 7,848 summarized dev decisions and 11,360 synthetic vectors.')
    for k,v in q['contrasts'].items():print(k,round(100*v['mean'],4),'pp; seeded',[round(x*100,4) for x in v['interval']],'empirical convolution',[round(x*100,4) for x in distribution(a['patterns'][k])])
    print('Decision:',q['decision'])

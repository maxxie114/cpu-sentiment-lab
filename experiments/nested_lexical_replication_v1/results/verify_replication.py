"""Public verification only. No paths to datasets, predictions or model files."""
import math,hashlib,json,argparse,itertools
from pathlib import Path
from verify_rep_lock import validate,external,need,read,h,LOCK,SEEDS,FOLDS,MODES
ROOT=Path(__file__).resolve().parent;E=ROOT/'evidence'
TARGETS='8ae330f021e1d700cb65fec90b2c1e2e79f7d7e1e47df0d0eb20f836470a3808'
PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'))
KEYS=[a+'_minus_'+b for a,b in PAIRS]

def sha(x,compact=False):
    t=json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False) if compact else json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n'
    return hashlib.sha256(t.encode()).hexdigest()

def hashstr(k):return type(k) is str and len(k)==64 and set(k)<=set('0123456789abcdef')
def near(x,y):return math.isclose(x,y,abs_tol=1e-13,rel_tol=1e-13)

def teachers(s,panel,lines):
    need(panel['protocol']==LOCK and set(panel['folds'])==set('1234') and len(lines)==27 and lines[-2]=='targets '+TARGETS,'teacher panel')
    rows=[];total=0
    for k in '1234':
        q=s['folds'][k];v=panel['folds'][k];proof=v['summary'];slot=1+(int(k)-1)*6;need(lines[slot]=='outer '+k and v['protocol']==sha(dict(protocol=LOCK,fold=int(k),ordered=q['ordered_hash']),True),'outer seal')
        need(len(v['parts'])==5 and 0<=v['probability_error']<1e-13 and proof['n']==q['fit']==sum(r['query'] for r in v['parts']),'target rows')
        need(proof['groups']==q['rotation']['groups'] and .8*proof['n']<=proof['changed']<=q['rotation']['movable'] and .03<proof['mean_abs_change']<=1 and proof['pass_variation'] is True,'teacher variation');total+=proof['n']
        need(set(proof['digests'])=={'aligned','rotated'} and len(set(proof['digests'].values()))==2 and all(hashstr(t) for t in proof['digests'].values()),'target hash')
        for j,r in enumerate(v['parts']):
            need(r['protocol']==v['protocol'] and all(r[a]==b for a,b in q['inner']['folds'][j].items()),'target membership')
            need(lines[slot+j+1]==f"inner {j} {r['fit']} {r['query']} {round(r['wall_s'],4)}" and 0<r['wall_s']<math.inf and 0<r['cpu_s']<math.inf and 0<r['peak_mib']<4096,'teacher ledger')
            z=r['numerics'];g=z['newton']['gradient'];need(r['width']>0 and r['unknown']>=0 and all(hashstr(r[t]) for t in ('primary','alternate','scale','vocab')) and hashstr(z['coefficient_commitment']),'solver IDs')
            need(0<=g<1e-7 and near(z['margin_bound'],math.sqrt(2)*g/.25) and z['min_abs_margin']>z['margin_bound'] and 0<=z['max_margin_gap']<1e-4 and abs(z['newton']['objective']-z['lbfgs']['objective'])<1e-6,'solver');rows.append(r)
    need(len(rows)==20 and total==227770,'teacher count');return dict(teacher_seconds=math.fsum(r['wall_s'] for r in rows),teacher_cpu_s=math.fsum(r['cpu_s'] for r in rows),teacher_peak_mib=max(r['peak_mib'] for r in rows),targets=total,max_logit_error=max(r['numerics']['max_margin_gap'] for r in rows))

def training(s,t,ex,fr,lines):
    need(sha(t)==fr['targets']==ex['targets']==TARGETS and ex['protocol']==fr['protocol']==LOCK and sha(ex)==fr['execution'],'freeze chain')
    need(set(fr['models'])==set(ex['arms'])==set(s['order']) and len(set(fr['models'].values()))==24 and len(lines)==98,'study size')
    steps=0;size=0;charges=[];cpu=wall=peak=0.;streams={};targets=set();states=set();slack=[]
    for j,name in enumerate(s['order']):
        k,seed,mode=name.split('-');f=s['folds'][k];plan=f['schedules'][seed];row=ex['arms'][name];mid=row['midpoint'];v=row['terminal'];q=row['done'];clock=row['ledger'];source='gold-smoothing-0.035' if mode=='uniform' else t['folds'][k]['summary']['digests'][mode];b=sha(dict(protocol=LOCK,targets=TARGETS,arm=name,method=source,ordered=f['ordered_hash'],passes=plan['passes']),True)
        status=lines[1+4*j].split();need(status[:2]==['next',name] and int(status[2])>=int(status[3])==1369500000-j*13500000,'disk margin');slack.append(int(status[2])-int(status[3]));need(len(clock)==6,'ledger size');used=0.
        for i in range(3):
            op=clock[f'{i:04d}.open'];cl=clock[f'{i:04d}.closed'];need(op==dict(binding=b,prior=used,maximum=min(90.,180.-used)) and cl['opening']==sha(op) and 0<=cl['elapsed']<=op['maximum'],'charge');used+=cl['elapsed']
            if not i:continue
            piece=mid if i==1 else v;duration=piece['wall_s' if i==1 else 'seconds'];kind='trace' if i==1 else 'commit'
            need(piece['binding']==b and piece['step']==i*2*plan['per_epoch'] and all(hashstr(piece[z]) for z in ('trace','stats','model','rng')),'trace header')
            need(lines[1+4*j+i]==f"{kind} {name} {piece['step']} {round(used,6)}" and 0<duration<=cl['elapsed'] and 0<piece['cpu_s']<math.inf and 0<piece['peak_mib']<4096,'timing');wall+=duration;cpu+=piece['cpu_s'];peak=max(peak,piece['peak_mib']);tag=(piece['trace'],piece['rng']);need(streams.setdefault((k,seed,i),tag)==tag,'matched triplet')
        need(v['previous'] is None and 0<v['bytes']<=s['state_cap'] and hashstr(v['payload']) and 0<=v['mean_ce']<math.inf and 0<=v['clipped']<=2*plan['per_epoch'],'terminal state');states.add(v['payload']);size+=v['bytes']
        need(hashstr(q['target']) and hashstr(mid['target']) and q['target']!=mid['target'],'target trace');targets.add(q['target'])
        need(q==dict(name=name,binding=b,steps=plan['updates'],initial=s['initial'][seed],trace=v['trace'],target=q['target'],model=v['model'],history=sha(v),midpoint=sha(mid),charged_s=used) and q['model']==fr['models'][name] and used<=180 and hashstr(row['done_hash']) and sha(q)==row['done_hash'],'terminal record')
        need(lines[4+4*j]=='done '+name+' '+row['done_hash'],'completion event');steps+=q['steps'];charges.append(used)
    need(len(streams)==16 and steps==28536 and len(targets)==len(states)==24,'completion counts')
    return dict(steps=steps,states=len(states),bytes=size,charged_s=math.fsum(charges),max_arm_s=max(charges),training_s=wall,cpu_s=cpu,peak_mib=peak,closed_reservations=72,min_disk_slack=min(slack))

def lineage(s,ex,fr,marker,rc,q,a):
    need(all(x['protocol']==LOCK for x in (ex,fr,marker,q,a)) and all(x['targets']==TARGETS for x in (ex,fr,marker,q,a)),'record scope')
    need(all(z['original_test_opened'] is False and z['original_dev_opened'] is False for z in (s,fr,marker,q)) and marker['pilot_included'] is False and q['pilot_included'] is False and s['scope']==q['scope'],'evaluation scope')
    need(marker['indices']=={k:v['query_hash'] for k,v in s['folds'].items()} and set(rc['caches'])==set(s['order']) and len(set(rc['caches'].values()))==24 and all(hashstr(k) for k in rc['caches'].values()),'query inventory')
    need(sha(fr)==a['freeze']==q['freeze']==marker['freeze'] and sha(q)==rc['report']==a['report'] and sha(marker)==rc['marker'] and sha(rc)==a['receipt'],'score links')

def summary(z,hist,n,pooled):
    methods=z['methods'];pairs=z['contrasts'];need(n==z['roots'] and set(methods)==set(MODES) and set(pairs)==set(hist)==set(KEYS),'summary layout')
    for mode,x in methods.items():
        need(set(x['seeds'])==set(SEEDS) and all(r['n']==n and type(r['correct']) is int and 0<=r['correct']<=n and 0<=r['ce']<math.inf and n*r['ce']>=(n-r['correct'])*math.log(2)-1e-8 for r in x['seeds'].values()),'seed accuracy or CE')
        need(x['n']==2*n and sum(y['correct'] for y in x['seeds'].values())==x['correct'] and x['accuracy']==x['correct']/(2*n) and near(x['ce'],math.fsum(y['ce'] for y in x['seeds'].values())/2),'method totals')
    for key,(l,r) in zip(KEYS,PAIRS):
        p=hist[key];row=pairs[key];need(sum(p.values())==n and all(type(v) is int and v>0 and set(k)<=set('0+-') and len(k)==2 for k,v in p.items()),'joint patterns');fixed=lost=0
        for j,seed in enumerate(SEEDS):
            u,v=[methods[method]['seeds'][seed]['correct'] for method in (l,r)];f,b=[sum(count for tag,count in p.items() if tag[j]==mark) for mark in '+-'];need(f-b==u-v and f<=min(u,n-v) and b<=min(n-u,v),'possible switches');need(row['seeds'][seed]==dict(n=n,fixed=f,lost=b,difference=(f-b)/n),'seed differences');fixed+=f;lost+=b
        need(row['n']==2*n and row['fixed']==fixed and row['lost']==lost and row['difference']==(fixed-lost)/(2*n) and near(row['ce_change'],methods[l]['ce']-methods[r]['ce']),'contrast')
        if pooled:need(len(row['interval'])==2 and -1<=row['interval'][0]<=row['difference']<=row['interval'][1]<=1,'interval')

def outcomes(s,q,a):
    need(q['pilot_included'] is False and q['primary']==s['primary'] and q['draws']==a['draws']==20000 and q['rng']==20270110 and a['roots']==4872 and a['decisions']==29232 and 0<=a['max_ce_error']<1e-12,'population')
    folds=q['folds'];need(set(folds)==set(a['patterns'])==set('1234'),'fold identity');hist={key:{} for key in KEYS};n=0
    for k,v in folds.items():
        m=s['folds'][k]['queries'];summary(v,a['patterns'][k],m,False);n+=m
        for label,t in a['patterns'][k].items():
            for signs,count in t.items():hist[label][signs]=hist[label].get(signs,0)+count
    need(n==4872,'root count');summary(q['pooled'],hist,n,True);pool=q['pooled']['methods']
    for mode,row in pool.items():
        for seed,stat in row['seeds'].items():
            group=[v['methods'][mode]['seeds'][seed] for v in folds.values()];need(stat['correct']==sum(x['correct'] for x in group) and near(stat['ce'],math.fsum(x['ce']*x['n'] for x in group)/n),'fold contributions')
    a1=pool['aligned'];other=['rotated','uniform'];g=dict(both_starts=all(a1['seeds'][seed]['correct']>pool[m]['seeds'][seed]['correct'] for m in other for seed in SEEDS),both_net=all(a1['correct']-pool[m]['correct']>=98 for m in other),both_loss=all(a1['ce']<=pool[m]['ce'] for m in other),fold_consistency=all(sum(v['methods']['aligned']['correct']>v['methods'][m]['correct'] for v in folds.values())>=3 for m in other))
    need(a['gate']==q['gate']==g and q['replicated'] is all(g.values()),'replication decision')

def convolution(bins):
    # Condition on the observed joint sign pair in each fold, not independent Bernoullis.
    origin=0;n=0;vec=[1.];pruned=0.
    for hist in bins:
        size=sum(hist.values());n+=size;q=[0.]*5
        for code,m in hist.items():q[2+code.count('+')-code.count('-')]+=m/size
        weights=[(j,v) for j,v in enumerate(q) if v>0]
        for _ in range(size):
            z=[0.]*(len(vec)+4);origin-=2
            for j,v in weights:
                for i,w in enumerate(vec):z[i+j]+=v*w
            a=0;b=len(z)
            while a+1<b and z[a]<1e-20:pruned+=z[a];a+=1
            while b>a+1 and z[b-1]<1e-20:b-=1;pruned+=z[b]
            vec=z[a:b];origin+=a
    need(pruned<1e-10 and abs(math.fsum(vec)-1.)<1e-9,'mass');cdf=list(itertools.accumulate(vec));return [(origin+next(j for j,v in enumerate(cdf) if v>=t))/(2*n) for t in (.025,.975)]

AUDIT='35c3e4ee44fdac4a5e299acbb1c041b8ebf5f72f1d0b6de75f7420d416b524f9'

def run(protocol=None,**kwargs):
    need(h(ROOT/'protocol.json')==LOCK,'protocol');s=read(ROOT/'protocol.json');validate(s);external(s,**kwargs)
    if protocol:need(h(protocol)==LOCK,'external prefit')
    need(h(E/'targets.json')==TARGETS and h(E/'audit.json')==AUDIT,'evidence pins')
    t,ex,fr,m,rc,q,a=[read(E/(k+'.json')) for k in ['targets','execution','freeze','marker','receipt','report','audit']]
    cost=teachers(s,t,(E/'targets.log').read_text().splitlines());cost.update(training(s,t,ex,fr,(E/'training.log').read_text().splitlines()));lineage(s,ex,fr,m,rc,q,a);outcomes(s,q,a);return q,a,cost

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['pilot','sparse','student','lexical','protocol']:p.add_argument('--'+k,type=Path)
    q,a,cost=run(**vars(p.parse_args()));print('4 training folds only. 24 standalone models, 29,232 new decisions.');print(cost)
    for name,z in q['pooled']['contrasts'].items():
        alt=convolution([a['patterns'][k][name] for k in '1234']);need(max(abs(x-y) for x,y in zip(alt,z['interval']))<.002,'seeded quantile plausibility');print(name,'net',z['fixed']-z['lost'],'pp',round(100*z['difference'],4),'seeded',[round(100*t,4) for t in z['interval']],'convolution',[round(100*t,4) for t in alt])
    print('Replication decision:',q['replicated'],'(not independent validation)')

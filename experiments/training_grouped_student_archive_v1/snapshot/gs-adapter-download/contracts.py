"""Arithmetic and fail-closed planning checks only. No training or evaluation imports."""
from pathlib import Path
import ast,hashlib,json,math,os,random,struct
from collections import Counter
ROOT=Path(__file__).resolve().parent
BASE='8300039993b851443c2954937e7c1fd6b98653f7'
PLAN='b5d6ebdd70f196bb6efe69527b2c69505b8bc385b0156a88366b6b4318aeb7c9'
LOCK='a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'
PINS={'student':'4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f',
      'lexical':'fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba',
      'pilot':'4f1e018afe57c616a93b3914460b83d3a419cbb28aa8828e2647c41e105e2551',
      'replication':'bc9a2cf4ea53541438ac6e68b215b675f31bb201618dc1bd537a4cc33b2cc89f',
      'structure':'88bbefc23018352a0944485b7a9d9e6c05f7b5a3880e107df03825f99b0a5a52'}
ASSIGNMENT='905760384e52d209b34e33024d5f70e416de27bfccfa4b2d2a04c9b47676b101'
HELPERS={'census.py':'ff8b2c4a4fc29931711ab7e6cf9a9be4fd9d8e1cd5d2b602d6f4f289f1f65561','graph_tools.py':'67d9b1533389ab6142fac5a96d6d45b6ca155dda4858a4fe4512f761753b59ea','verify_structure.py':'a97be7b8daba706dd46f1ba46fdd220f0a9d4c846738b2f961725bbe4383b98c','cohorts.py':'c2e8b111119bf97aa43bd7f8b8dc8b3a6bbbb7f7050a15f8066ac3f82e67db80','anchors.py':'5592050c3e590299916ac89121566379fb2d2d6f060bf913e4b68f655a517892'}
SOURCE=('DESIGN.md','contracts.py','build_rosters.py','test_contracts.py','test_operator.py')
SEEDS=(601,607);FOLDS=tuple(range(5));MODES=('aligned','rotated','uniform');EPOCHS=4;BATCH=192;RATE=.002
ARCH=dict(vocab_size=30522,width=64,layers=2,heads=4,max_len=64,dropout=.12,lexical=32)
TOTAL=66210;ROOTS=6047;FIT=52968;QUERIES=(1210,1209,1210,1209,1209);STEPS=1104;TEACHERS=25
FLOOR=1000000000;MISC=32000000;TRANSFER=13500000;STATE=13500000;STAGE=8000000;CAP=180;WINDOW=90

def check(cond,why):
    if not cond:raise ValueError(why)
def sha(p):
    check(p.is_file() and p.resolve()==Path(os.path.abspath(p)),'not regular: '+p.name);return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p,expected):check(sha(p)==expected,'digest: '+p.name);return p
def load(p,key):return json.loads(pin(p,key).read_bytes())
def digest(value):return hashlib.sha256(json.dumps(value,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def valid(v):return type(v) is str and len(v)==64 and set(v)<=set('0123456789abcdef')
def packed(values):return struct.pack('<'+'i'*len(values),*values)
def tag(values):return hashlib.sha256(packed(values)).hexdigest()
def names():
    result=[]
    for k in FOLDS:
        for seed in SEEDS:
            a=MODES if seed==601 else MODES[::-1];shift=(k-1)%3
            result.extend(f'{k}-{seed}-{m}' for m in a[shift:]+a[:shift])
    return result

def parameters(w=64):
    return dict(lookup=30522*32,projection=32*w,positions=64*w,embedding_norm=2*w,
                encoders=2*(4*w*w+4*w+4*w*w+3*w+4*w),pool_head=6*w+3*w*w+w+2*w+2)

# AST equality against the PR54 functions is checked in parents(). Do not import its model module.
def batches(lens,k,s,e,batch=BATCH):
    check(k in FOLDS and s in SEEDS and 0<=e<EPOCHS and batch>0,'pass');ids=list(range(len(lens)));g=random.Random(100000*s+100*k+e);g.shuffle(ids);out=[]
    for start in range(0,len(ids),batch*16):
        pool=sorted(ids[start:start+16*batch],key=lens.__getitem__);out.extend(pool[j:j+batch] for j in range(0,len(pool),batch))
    g.shuffle(out);check(sorted(i for a in out for i in a)==list(range(len(lens))) and len(out)==math.ceil(len(lens)/batch),'batch plan');return out

def rate(j,total):
    check(0<=j<total,'rate bounds');warm=max(1,round(.08*total));return RATE*((j+1)/warm if j<warm else .2+.4*(1+math.cos(math.pi*(j-warm)/max(1,total-warm-1))))

def equivalent(file1,file2,keys):
    def defs(p):return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef)}
    a,b=defs(file1),defs(file2);check(all(k in a and a[k]==b.get(k) for k in keys),'function drift')

def shuffled_check(lengths,k,seed,epoch,layout):
    # Alternate representation: shuffle (ordinal,length), bucket positions, shuffle indices of batches.
    r=random.Random(seed*10**5+k*100+epoch);pool=list(enumerate(lengths));r.shuffle(pool);ids=[]
    for start in range(0,len(pool),3072):
        block=pool[start:start+3072];by_len={}
        for i,n in block:by_len.setdefault(n,[]).append(i)
        flat=[i for n in sorted(by_len) for i in by_len[n]];ids.extend(flat[i:i+192] for i in range(0,len(flat),192))
    order=list(range(len(ids)));r.shuffle(order);check(layout==[ids[i] for i in order],'alternative sampler')

def schedule(lengths,k,seed):
    check(len(lengths)==FIT and min(lengths)>=3 and max(lengths)<=64,'lengths');plans=[]
    for e in range(4):
        b=batches(lengths,k,seed,e);shuffled_check(lengths,k,seed,e,b);sizes=list(map(len,b));check(Counter(sizes)=={192:275,168:1},'short batch');widths=[max(lengths[i] for i in row) for row in b]
        plans.append(dict(epoch=e,shuffle=seed*100000+100*k+e,dropout=10000000+seed*100000+100*k+e,passes=digest(b),
                short_step=1+e*276+sizes.index(168),padded=sum(p*w for p,w in zip(sizes,widths)),peak_width=max(widths),
                attention_units=sum(p*w*w for p,w in zip(sizes,widths))))
    return plans

def rotation_bounds(counts):
    # A size-two pool can split into two singletons; for n>=3 at most one singleton remains.
    check(all(type(x) is int and x>0 for x in counts),'pool size');low=sum(n-1 for n in counts if n>=3);high=sum(n for n in counts if n>=2)
    return dict(pools=len(counts),singletons=counts.count(1),pairs=counts.count(2),minimum_movable=low,maximum_movable=high)

def variation(n,changed,mean):
    check(type(n) is int and type(changed) is int and 0<=changed<=n and n>0 and 0<=mean<=1,'shift domain');return changed*5>=4*n and mean>.03

def ledger(windows):
    check(len(windows)<=3,'reservation count');used=0.;stopped=False
    for dt in windows:
        left=min(WINDOW,CAP-used);check(not stopped and left>3,'time guard')
        if dt is None:used+=left;stopped=True
        else:check(type(dt) in (int,float) and math.isfinite(dt) and 0<=dt<=left,'reservation overrun');used+=dt
    return dict(charged=used,closed=len(windows)==3 and not stopped,interrupted=stopped)

def prefix(completed,dirs,partial=False):
    check(not partial and len(completed)<=30 and completed==names()[:len(completed)] and set(dirs)==set(completed) and len(dirs)==len(completed),'unverified prefix');return len(completed)

def space(complete=0,initial=False):
    check(type(complete) is int and 0<=complete<=30 and (not initial or complete==0),'terminal count')
    return FLOOR+MISC+TRANSFER+(30-complete)*STATE+(STAGE if initial else 0)

def disk(free):
    check(type(free) is int and free>=0,'bytes');return dict(free=free,reserve=FLOOR,incidentals=MISC,transfer=TRANSFER,terminal=STATE,staging=STAGE,
        before_targets=space(initial=True),before_students=space(),initial_shortfall=max(0,space(initial=True)-free),student_shortfall=max(0,space()-free),
        enough_for_staging=free>=space(initial=True),enough_for_students=free>=space(),margin_data_bytes=2*8*5*FIT)

def timing(t):
    check(len(t['seconds'])==len(t['widths'])==64 and min(t['seconds'])>0 and math.isclose(math.fsum(t['seconds'])*1188/64,t['projected_s']),'reference timing')
    projected=t['projected_s']*STEPS/1188;arm=1.5*projected+12;segment=.75*projected+10
    return dict(reference_s=t['projected_s'],reference_peak_mib=t['peak_mib'],reference_state_bytes=t['state_bytes'],scaled_s=projected,screen_arm_s=arm,screen_segment_s=segment,
        passes=arm<=CAP and segment<=WINDOW and t['peak_mib']<1200 and t['state_bytes']<STATE)

def advancement(rows):
    check(set(rows)=={'rotated','uniform'},'controls');passed=True
    for z in rows.values():
        check(len(z['by_start'])==2 and len(z['by_block'])==5 and sum(z['by_start'])==sum(z['by_block'])==z['net'] and math.isfinite(z['ce_change']),'gate sums')
        check(all(type(x) is int and abs(x)<=ROOTS for x in z['by_start']) and all(type(x) is int and abs(x)<=2*n for x,n in zip(z['by_block'],QUERIES)),'gate ranges')
        passed=passed and z['net']*100>=2*ROOTS and min(z['by_start'])>0 and z['ce_change']<=0 and sum(x>0 for x in z['by_block'])>=4
    return passed

def paired_rate(net,roots):
    check(type(roots) is int and roots>0 and type(net) is int and abs(net)<=2*roots,'paired denominator');return net/(2*roots)

def analysis():return dict(primary='aligned_minus_rotated',controls=['rotated','uniform'],contrasts=3,net_min=math.ceil(2*ROOTS/100),positive_blocks=4,positive_starts=2,max_loss_change=0,unit='full component',groups=5213,largest=436,draws=20000,rng=20270115,ranks=[500,19500],denominator='twice sampled roots',ties_negative=True,leave_one_group_out=True)

def blueprint():
    rates=[rate(i,STEPS) for i in range(STEPS)];return dict(base=BASE,assignment=ASSIGNMENT,arch=ARCH,parameter_parts=parameters(),parameters=sum(parameters().values()),seeds=list(SEEDS),
        order=names(),inner_fits=TEACHERS,targets=5*FIT,epochs=4,batch=192,full_batches=275,short_batch=168,per_epoch=276,stops=[276,552,828,1104],midpoint=552,terminal=1104,
        observations=FIT*4*30,updates=STEPS*30,arms=30,triplets=10,teachers_per_block=5,terminal_files=30,reservations=90,cap=CAP,window=WINDOW,arm_cap_total=30*CAP,
        evaluation_batch=128,evaluation_batches=6*sum(math.ceil(n/128) for n in QUERIES),decisions=6*ROOTS,per_method=2*ROOTS,minimum_changed=math.ceil(4*FIT/5),
        peak_rate=max(rates),initial_rate=rates[0],final_rate=rates[-1],warmup=round(.08*STEPS),rate_digest=digest(rates),decay=.02,clip=1.,mix=.35,smoothing=.035,analysis=analysis())

def parents(student,pilot,replication,lexical,structure):
    a=load(student/'protocol.json',PINS['student']);b=load(pilot/'protocol.json',PINS['pilot']);c=load(replication/'protocol.json',PINS['replication']);l=load(lexical/'protocol.json',PINS['lexical']);g=load(structure/'aggregate.json',PINS['structure'])
    check(a['base']==b['base']==c['base']==l['base']==BASE and a['cache_lock']==LOCK and a['prior']==b['sparse']==c['sparse']==l['prior'],'lineage')
    check(a['initial']==b['initial']==c['initial'] and len(set(a['initial'].values()))==2 and set(a['initial'])=={'601','607'} and all(valid(x) for x in a['initial'].values()),'initial identities')
    check(a['seeds']==c['seeds']==list(SEEDS) and set(b['plans'])==set(map(str,SEEDS))==set(b['initial']),'seed schemas')
    check(a['arch']==b['arch']==c['arch']==ARCH and a['runtime']==b['runtime']==c['runtime'] and all(v['parameters']==sum(parameters().values())==1062786 and v['batch']==BATCH and v['epochs']==EPOCHS and v['peak_lr']==RATE for v in [a,b,c]),'student recipe')
    check(c['student']==b['parent']['protocol']==PINS['student'] and b['lexical_protocol']==c['lexical']==PINS['lexical'] and c['pilot']==PINS['pilot'] and l['penalty']==.25,'method pins')
    check(a['label_smoothing']==b['smoothing']==c['smoothing']==.035 and b['lexical_fraction']==c['lexical_fraction']==.35 and c['decay']==b['decay']==a['weight_decay']==.02,'supervision')
    check(c['spare']==FLOOR and c['state_cap']==STATE and c['transfers']==TRANSFER and c['incidentals']==MISC and c['cap']==CAP and c['reservation']==WINDOW,'existing caps')
    for folder,spec,files in [(student/'span-net',a,['net_core.py','net_study.py','net_eval.py']),(pilot/'nested-student',b,['components.py','transfer.py','precheck.py','timing.json']),(replication/'nr-code',c,['replicate.py','rep_eval.py']),(lexical/'nb-complement',l,['linear.py'])]:
        for n in files:pin(folder/n,spec['source'][n])
    equivalent(Path(__file__),student/'span-net/net_core.py',('batches','rate'));t=load(pilot/'nested-student/timing.json',b['source']['timing.json'])
    check(g['proposed']['assignment']==ASSIGNMENT and g['proposed']['structurally_feasible'] is True and g['graph']['rows']==TOTAL and g['graph']['roots']==ROOTS,'structural reference')
    return a,b,c,l,g,t

"""Isolated training, admission, recovery and folded-model freeze. No scoring entry point."""
from pathlib import Path
import os,math,time,shutil,hashlib,argparse
from zipfile import ZipFile
import torch
import fw as prior
from fw import c,fc,st,ne,check,read,sha256,digest,encoded,save_new,previous,oldname,trace_check
import basis,pilot

HERE=Path(__file__).resolve().parent
ORDER=('601-aligned','601-rotated','607-rotated','607-aligned');SEEDS=(601,607);RNG=20270107;DRAW=20000
CODE=('DESIGN.md','design_input.md','timing.json','pilot.py','basis.py','lb.py','lb_eval.py','test_basis.py')
DESIGN='188b2400d069706164d2beac64f71dea809493639ce09d2b1d0c9c40cf1a795c'
PILOT='0bc55f74ab0aea7820aa0a723db687a0fb0f93208010442948063cf9e0ba430b'
EARLIER='4e4d37bbd565cba7772ccaf7dd5847fd642bb9eb650d688b97986cca596e70c2'

def parse(name):check(name in ORDER,'arm');seed,mode=name.split('-');return int(seed),mode

def budget(t):
    check(t['peak_mib']<1200 and t['checkpoint_projection']<st.MAX_BYTES and len(t['measured'])==64 and min(t['measured'])>0,'pilot measurements');per=math.fsum(t['measured'])/64*1188
    check(math.isclose(t['arm_seconds'],per) and math.isclose(t['total_seconds'],4*per) and 1.5*per+12<=st.CAP and .75*per+10<=st.WINDOW,'time');check(t['initial_equal'] and t['synthetic_logit_error']<1.e-4 and t['synthetic_merge_error']<1e-5,'folding')

def prepare(a):
    import cpu_sentiment.repr_model as rm
    old=previous(a.previous);s=old['protocol'];pilotdata=read(c.prior.pin(HERE/'timing.json',PILOT));budget(pilotdata);c.prior.pin(HERE/'DESIGN.md',DESIGN)
    family=read(c.prior.pin(Path(prior.__file__).parent.parent/'protocol.json',EARLIER));check(family['parent']==prior.PINS and family['sample']==s['folds'][0] and family['initial']==s['initial'],'control history')
    for name in ('fw.py','families.py'):c.prior.pin(Path(prior.__file__).parent/name,family['source'][name])
    for mod in (c,st,ne):c.prior.pin(Path(mod.__file__),s['source'][Path(mod.__file__).name])
    for mod in (fc,st.engine):c.prior.pin(Path(mod.__file__),s['execution_helpers'][Path(mod.__file__).stem])
    c.prior.pin(Path(c.prior.__file__),s['prior_source']);check(s['runtime']==fc.runtime() and s['arch']==c.ARCH and c.EPOCHS==4 and c.BATCH==192,'runtime')
    source=read(c.prior.pin(a.cache/'lock.json',s['cache_lock']))['sources']['pr27_source'];check(len(source)==73 and {t.name:sha256(t) for t in Path(rm.__file__).parent.glob('*.py')}==source and s['base']=='8300039993b851443c2954937e7c1fd6b98653f7','PR27')
    fit,held=pilot.inputs(a);views,info=basis.load(a.teacher,a.vocab,fit);check(info==pilotdata['basis'],'basis identity');fit['views']=views;init={}
    for seed in SEEDS:
        key=str(seed);plan=family['plans'][key];check(plan==s['plans']['0-'+key] and plan['epoch_digests']==[digest(c.batches(fit['lens'],0,seed,i)) for i in range(4)],'schedule')
        ctrl=family['controls'][key];ex=old['execution']['arms'][oldname(seed)];check(ctrl['model']==ex['done']['model']==old['freeze']['arms'][oldname(seed)]['model'] and ctrl['cache']==old['receipt']['caches'][oldname(seed)],'baseline identity');trace_check(ex['records'],ctrl)
        for v in views.values():
            m,opt,t=basis.start(seed,v);fold,d=basis.fold(m);check(t==s['initial'][key]==d['folded'] and d['update_l2']==0 and sum(z.numel() for z in m.parameters())==pilotdata['parameters']==1087362,'initial equivalence')
            check(c.weights(m.state_dict())==init.setdefault(key,c.weights(m.state_dict())),'aligned and rotated same start');del m,opt,fold
    sp=dict(name='lexical-basis-v1',base=s['base'],parent=prior.PINS,prior_protocol=EARLIER,sparse=s['prior'],source={f:sha256(HERE/f) for f in CODE},runtime=s['runtime'],sample=s['folds'][0],arch=c.ARCH,parameters=s['parameters'],training_parameters=pilotdata['parameters'],basis=info,initial=s['initial'],train_start=init,plans=family['plans'],controls=family['controls'],order=list(ORDER),updates=4752,batch=c.BATCH,epochs=c.EPOCHS,peak_lr=c.RATE,decay=c.DECAY,smoothing=c.SMOOTH,cap=st.CAP,reservation=st.WINDOW,state_cap=st.MAX_BYTES,spare=1000000000,transfers=57000000,incidentals=12000000,primary='aligned_minus_rotated',rng=RNG,draws=DRAW,gate_net=47,original_dev_opened=False,original_test_opened=False,teacher_supervision=True,nominee='unchanged seed201',scope='Exploratory training fold 0; pretrained SST-2 teacher input table may encode omitted examples. Not independent validation.')
    return sp,fit,held

def binding(pin,name,sp):
    s,v=parse(name);return digest(dict(protocol=pin,name=name,slots=sp['sample']['methods']['matched_block']['ordered_hash'],basis=sp['basis']['basis_digests'][v],schedule=sp['plans'][str(s)]['epoch_digests']))

def start(name,s,fit):
    seed,mode=parse(name);v=fit['views'][mode];t=s['sample'];check(c.tensorhash(v)==s['basis']['basis_digests'][mode] and c.arrayhash(fit['ids'])==t['methods']['matched_block']['ordered_hash'],'basis or roster')
    check(len(fit['x'])==len(fit['y'])==t['methods']['matched_block']['n'] and list(map(len,fit['x']))==fit['lens'] and c.arrayhash(fit['lens'])==t['lengths_digest'] and c.arrayhash(fit['y'])==t['labels_digest'],'labels or masks')
    m,opt,initial=basis.start(seed,v);check(initial==s['initial'][str(seed)] and c.weights(m.state_dict())==s['train_start'][str(seed)],'start');return m,opt

def train(d,name,pin,s,fit,segments=2):
    check(segments in (1,2) and not (d/'done.json').exists(),'finished arm');seed,mode=parse(name);key=str(seed);plan=s['plans'][key];ctrl=s['controls'][key];b=binding(pin,name,s);clock=d/'clock';d.mkdir(exist_ok=True)
    with st.reserve(clock,b):
        model,opt=start(name,s,fit);model.train();rows,prev=st.records(d,b,plan);trace_check(rows,ctrl);hist,stats=st.restore(d,b,model,opt,plan,rows)
    for slot,stop in enumerate(plan['checkpoints'][len(rows):len(rows)+segments],start=len(rows)):
        with st.reserve(clock,b) as deadline:
            t=time.monotonic();cpu=time.process_time()
            for e in range(len(hist)//plan['per_epoch'],stop//plan['per_epoch']):
                bb=c.batches(fit['lens'],0,seed,e);check(digest(bb)==plan['epoch_digests'][e],'batch order');c.epoch_seed(0,seed,e)
                for batch in bb:
                    check(time.monotonic()+3<deadline,'segment budget');trace,r=c.step(model,opt,[fit['x'][i] for i in batch],[fit['y'][i] for i in batch],len(hist),plan['steps']);hist.append(trace);stats.append(r)
            check(stop==len(hist) and ctrl['prefixes'][slot]==dict(step=stop,trace=digest(hist),rng=c.tensorhash(torch.get_rng_state())),'matched trace');prev=st.write(d,b,prev,model,opt,hist,stats,plan,t,cpu)
        print('commit',name,stop,round(st.clock(clock,b)[0],6),flush=True)
    if len(hist)==plan['steps']:
        q=dict(name=name,binding=b,initial=s['initial'][key],steps=len(hist),trace=digest(hist),model=c.weights(model.state_dict()),history=prev,charged_s=st.clock(clock,b)[0]);save_new(d/'done.json',encoded(q));print('done',name,sha256(d/'done.json'),flush=True)

def inspect(d,name,pin,s,fit):
    seed,mode=parse(name);key=str(seed);plan=s['plans'][key];b=binding(pin,name,s);rows,prev=st.records(d,b,plan);check(len(rows)==2,'incomplete states');trace_check(rows,s['controls'][key]);old=[];oldstat=[]
    for j in (1,2):
        m,opt=start(name,s,fit);history,stats=st.restore(d,b,m,opt,plan,rows[:j]);check(history[:len(old)]==old and stats[:len(oldstat)]==oldstat,'prefix drift');old,oldstat=history,stats
    q=read(d/'done.json');used,count=st.clock(d/'clock',b);ledger={z.name:read(z) for z in (d/'clock').iterdir() if not z.name.startswith('.pending-')}
    check(q==dict(name=name,binding=b,initial=s['initial'][key],steps=plan['steps'],trace=digest(history),model=rows[-1]['model'],history=prev,charged_s=used),'completion');weights,proof=basis.fold(m);check(proof['shared_l2']>0 and proof['update_l2']>0 and proof['parameters']==s['parameters'],'folded dimensions')
    plain=c.Student(**s['arch']);plain.load_state_dict(weights,strict=True);check(c.weights(plain.state_dict())==proof['folded'],'plain model');return dict(records=rows,done=q,done_hash=sha256(d/'done.json'),ledger=ledger,merge=proof)

def plain_model(s,fit,name,folder,z):
    # Historical endpoint files are not inputs to this function. Rebuild sealed standalone weights only.
    m,opt=start(name,s,fit);r=z['records'][-1];p=folder/f"step-{r['step']:04d}"/'state.pt';v=torch.load(c.prior.pin(p,r['payload']),weights_only=True,map_location='cpu',mmap=True)
    check(c.weights(v['model'])==r['model'] and v['binding']==r['binding'],'training state');m.load_state_dict(v['model'],strict=True);w,desc=basis.fold(m);check(desc==z['merge'],'fold changed');plain=c.Student(**s['arch']);plain.load_state_dict(w,strict=True);check(c.weights(plain.state_dict())==desc['folded'],'standalone model');return plain

def queue(a,s,fit):
    root=a.out/'arms';root.mkdir(exist_ok=True);check({t.name for t in root.iterdir()}<=set(ORDER),'arm folders');ex={};new=0
    for j,name in enumerate(ORDER):
        d=root/name
        if not (d/'done.json').exists():
            check(a.stage=='fit' and not any((root/t).exists() for t in ORDER[j+1:]),'incomplete or out of order')
            if new>=a.limit:return None
            free,need=prior.admission(root,s);print('next',name,free,need,flush=True);train(d,name,a.pin,s,fit);new+=1
        ex[name]=inspect(d,name,a.pin,s,fit)
    check(len({r['merge']['folded'] for r in ex.values()}|{z['model'] for z in s['controls'].values()})==6,'distinct endpoints')
    return dict(protocol=a.pin,arms=ex)

def package(a,s):
    check(a.pin and a.package and a.package_sha,'package');check(c.prior.pin(a.out/'protocol.json',a.pin).read_bytes()==encoded(s),'lock drift')
    with ZipFile(c.prior.pin(a.package,a.package_sha)) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==encoded(s),'archive')
        for k in CODE:check(z.read('lexical-basis/'+k)==(HERE/k).read_bytes(),'code')

def freeze(pin,ex):return dict(protocol=pin,execution=hashlib.sha256(encoded(ex)).hexdigest(),models={k:r['merge']['folded'] for k,r in ex['arms'].items()},original_dev_opened=False,original_test_opened=False)

def parser():
    p=prior.parser();p.add_argument('--teacher',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);return p

def location(a):
    prior.location(a);o=a.out.resolve()
    for path in (HERE,a.teacher.parent,a.vocab.parent):
        r=path.resolve();check(r!=o and o not in r.parents and r not in o.parents,'source overlap')

def execute(a):
    location(a);check(not a.out.exists() if a.stage=='lock' else (a.out/'protocol.json').exists(),'workspace')
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'scores').exists(),'already frozen');s,fit,_=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(s));print('lock',sha256(a.out/'protocol.json'));return
        package(a,s)
        if a.stage=='fit':check(isinstance(a.limit,int) and 1<=a.limit<=4 and not all((a.out/'arms'/t/'done.json').exists() for t in ORDER),'completed or bad limit')
        else:check(a.stage=='freeze','stage')
        ex=queue(a,s,fit)
        if a.stage=='freeze':fc.bind(a.out/'execution.json',ex);save_new(a.out/'freeze.json',encoded(freeze(a.pin,ex)));print('execution',sha256(a.out/'execution.json'),'freeze',sha256(a.out/'freeze.json'))
if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','fit','freeze'));p.add_argument('--limit',type=int);a=p.parse_args();fc.cpu(2);execute(a)

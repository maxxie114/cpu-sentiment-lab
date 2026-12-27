"""Nested lexical supervision: isolated target generation, then a paired four-student queue."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,os,math,shutil,time
import numpy as np,torch
import linear,components,transfer as aux,precheck,fw as prev
from fw import fc,c,st,ne,read,encoded,save_new,sha256,check,digest,oldname

HERE=Path(__file__).resolve().parent
ORDER=('601-aligned','601-rotated','607-rotated','607-aligned');SEEDS=(601,607);DRAW=20000;RNG=20270109
SOURCE=('DESIGN.md','structure.json','components.py','precheck.py','timing.json','transfer.py','nested.py','nested_eval.py','test_nested.py')
DESIGN='6a248a5246f91082694778cb12f247417c38c9f978c388a7f379146c216f6953'
TIMING='9c64668f5b3ce77bf3bc0b7eefd506f990752fa7885423d6dca2fbabbb992e71';STRUCT='7342196fb9ebc5089743e79ce99e8d6ec7e647b7541270c522c8bf652bddb023'
FAMILY='4e4d37bbd565cba7772ccaf7dd5847fd642bb9eb650d688b97986cca596e70c2';LEX='fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba'

def split(name):check(name in ORDER,'arm');seed,tag=name.split('-');return int(seed),tag

def prior_links(lex,full,pins):
    # The lexical comparison bound the six scoring records; PR58 also bound the training ledger.
    return full==pins and set(pins)=={'protocol','execution','freeze','audit','receipt','marker','report'} and lex=={k:v for k,v in pins.items() if k!='execution'}

def prepare(a):
    import cpu_sentiment.repr_model as rm
    p=c.prior;lex=read(p.pin(Path(linear.__file__).parent.parent/'protocol.json',LEX));p.pin(Path(linear.__file__),lex['source']['linear.py']);family=read(p.pin(Path(prev.__file__).parent.parent/'protocol.json',FAMILY));p.pin(Path(prev.__file__),family['source']['fw.py']);p.pin(Path(prev.__file__).parent/'families.py',family['source']['families.py'])
    old=prev.previous(a.previous);s=old['protocol'];check(s['runtime']==fc.runtime() and s['arch']==c.ARCH and s['batch']==c.BATCH==192 and s['epochs']==c.EPOCHS==4 and c.SMOOTH==.035,'runtime');p.pin(HERE/'DESIGN.md',DESIGN);precheck.guard(read(p.pin(HERE/'timing.json',TIMING)))
    check(s['base']==lex['base']==family['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and prior_links(lex['pins'],family['parent'],prev.PINS) and family['initial']==s['initial'] and family['sample']==s['folds'][0],'parent identity');p.pin(Path(p.__file__),s['prior_source']);prior=read(p.pin(p.HERE/'aggregate.json',s['prior']));prev.compatible(s,prior)
    check({q.name:sha256(q) for q in Path(rm.__file__).parent.glob('*.py')}==read(p.pin(a.cache/'lock.json',s['cache_lock']))['sources']['pr27_source'],'PR27')
    for mod in (st,c,ne):p.pin(Path(mod.__file__),s['source'][Path(mod.__file__).name])
    for mod in (fc,st.engine):p.pin(Path(mod.__file__),s['execution_helpers'][Path(mod.__file__).stem])
    fit,structure,held=aux.inputs(a.cache,s,prior);check(structure==read(p.pin(HERE/'structure.json',STRUCT)),'component identity');check(lex['folds'][0]['methods']['purged']['fit_hash']==lex['folds'][0]['methods']['matched_block']['fit_hash']==s['folds'][0]['methods']['matched_block']['fit_hash'],'membership')
    for seed in SEEDS:
        k=str(seed);plan=family['plans'][k];ctrl=family['controls'][k];name=oldname(seed);check(plan==s['plans']['0-'+k] and plan['checkpoints']==[594,1188] and plan['epoch_digests']==[digest(c.batches(fit['lens'],0,seed,i)) for i in range(4)],'schedule');prev.trace_check(old['execution']['arms'][name]['records'],ctrl)
        check(ctrl['model']==old['freeze']['arms'][name]['model'] and ctrl['cache']==old['receipt']['caches'][name],'control identity');m,opt=c.construct(seed);check(c.weights(m.state_dict())==s['initial'][k] and sum(t.numel() for t in m.parameters())==s['parameters']==1062786,'initial student');del m,opt
    spec=dict(name='nested-lexical-student-v1',base=s['base'],parent=prev.PINS,prior_protocol=FAMILY,lexical_protocol=LEX,lexical_source=lex['source']['linear.py'],sparse=s['prior'],source={k:sha256(HERE/k) for k in SOURCE},runtime=s['runtime'],sample=s['folds'][0],structure=structure,arch=c.ARCH,parameters=s['parameters'],initial=s['initial'],plans=family['plans'],controls=family['controls'],order=list(ORDER),updates=4752,batch=c.BATCH,epochs=c.EPOCHS,peak_lr=c.RATE,decay=c.DECAY,smoothing=c.SMOOTH,lexical_fraction=aux.MIX,alpha=linear.ALPHA,primary='aligned_minus_rotated',draws=DRAW,rng=RNG,gate_net=24,cap=st.CAP,reservation=st.WINDOW,state_cap=st.MAX_BYTES,states=4,spare=1000000000,transfers=13500000,incidentals=12000000,pretrained_teacher=False,training_lexical_targets=True,original_dev_opened=False,original_test_opened=False,nominee='unchanged seed201',scope='Exploratory training fold 0 only. Random student with pretrained WordPiece segmentation and nested linear training targets. No independent validation.')
    return spec,fit,held

def package(a,s):
    check(a.pin and a.package and a.package_sha,'published inputs');check(c.prior.pin(a.out/'protocol.json',a.pin).read_bytes()==encoded(s),'protocol drift')
    with ZipFile(c.prior.pin(a.package,a.package_sha)) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==encoded(s),'published lock')
        for k in SOURCE:check(z.read('nested-student/'+k)==(HERE/k).read_bytes(),'study source')

def targets(a,s,fit,create):
    if not create:prior=read(c.prior.pin(a.out/'targets.json',a.targets))
    t,r=aux.inner_scores(a.out/'inner',fit,s,a.pin,create)
    if create:save_new(a.out/'targets.json',encoded(r));print('targets',sha256(a.out/'targets.json'),r['summary']['pass_variation'],flush=True)
    else:check(r==prior,'target seal drift')
    check(r['summary']['pass_variation'],'insufficient variation');fit['targets']=t;fit['seal']=r['summary'];return r

def binding(pin,seal,name,s,fit):
    seed,mode=split(name);return digest(dict(protocol=pin,targets=seal,arm=name,slots=s['sample']['methods']['matched_block']['ordered_hash'],probability=fit['seal']['digests'][mode],schedule=s['plans'][str(seed)]['epoch_digests']))

def setup(name,s,fit):
    seed,mode=split(name);m,opt=c.construct(seed);check(c.weights(m.state_dict())==s['initial'][str(seed)],'random initial');v=s['sample'];p=fit['targets'][mode];check(c.arrayhash(fit['ids'])==v['methods']['matched_block']['ordered_hash'] and len(fit['x'])==len(fit['y'])==len(p)==v['methods']['matched_block']['n'],'slot assignment')
    check(c.arrayhash(fit['lens'])==v['lengths_digest'] and [len(z) for z in fit['x']]==fit['lens'] and c.arrayhash(fit['y'])==v['labels_digest'],'lengths or labels');check(linear.bytes_hash(p,'<f4')==fit['seal']['digests'][mode] and np.isfinite(p).all() and min(p)>=0. and max(p)<=1.,'target drift');return m,opt

def terminal(plan):return dict(plan,checkpoints=[plan['steps']])

def train(d,name,a,s,fit):
    check(not d.exists(),'prior arm exists; no restart');seed,mode=split(name);key=str(seed);plan=s['plans'][key];control=s['controls'][key];b=binding(a.pin,a.targets,name,s,fit);d.mkdir();cl=d/'clock'
    with st.reserve(cl,b):
        model,opt=setup(name,s,fit);model.train();hist=[];stats=[];soft=[];expect=aux.target_trace(fit,seed,mode);check(len(expect)==plan['steps'],'target plan')
    for j,stop in enumerate(plan['checkpoints']):
        with st.reserve(cl,b) as deadline:
            t=time.monotonic();proc=time.process_time()
            for e in range(len(hist)//plan['per_epoch'],stop//plan['per_epoch']):
                schedule=c.batches(fit['lens'],0,seed,e);check(digest(schedule)==plan['epoch_digests'][e],'batch order');c.epoch_seed(0,seed,e)
                for batch in schedule:
                    check(time.monotonic()+3<deadline,'segment budget');idx=len(hist);r,z,v=aux.step(model,opt,[fit['x'][i] for i in batch],[fit['y'][i] for i in batch],fit['targets'][mode][batch],idx,plan['steps']);check(v==expect[idx],'target stream');hist.append(r);stats.append(z);soft.append(v)
            header=dict(step=len(hist),trace=digest(hist),rng=c.tensorhash(torch.get_rng_state()));check(len(hist)==stop and header==control['prefixes'][j],'historical prefix')
            if j==0:
                stamp=dict(binding=b,**header,stats=digest(stats),soft=digest(soft),model=c.weights(model.state_dict()),wall_s=time.monotonic()-t,cpu_s=time.process_time()-proc,peak_mib=aux.rss_mb());save_new(d/'midpoint.json',encoded(stamp))
            else:prev_hash=st.write(d,b,None,model,opt,hist,stats,terminal(plan),t,proc)
        print('trace' if not j else 'commit',name,stop,round(st.clock(cl,b)[0],6),flush=True)
    done=dict(name=name,binding=b,initial=s['initial'][key],trace=digest(hist),steps=len(hist),soft=digest(soft),model=c.weights(model.state_dict()),history=prev_hash,midpoint=sha256(d/'midpoint.json'),charged_s=st.clock(cl,b)[0]);save_new(d/'done.json',encoded(done));print('done',name,sha256(d/'done.json'),flush=True)

def inspect(d,name,a,s,fit):
    seed,mode=split(name);key=str(seed);p=s['plans'][key];b=binding(a.pin,a.targets,name,s,fit);plan=terminal(p);mid=read(d/'midpoint.json');rows,prev_hash=st.records(d,b,plan);check(len(rows)==1,'one full terminal state');prev.trace_check([mid,rows[0]],s['controls'][key]);m,opt=setup(name,s,fit);hist,stats=st.restore(d,b,m,opt,plan,rows);u=aux.target_trace(fit,seed,mode);j=mid['step'];check(mid['binding']==b and j==p['checkpoints'][0] and mid['trace']==digest(hist[:j]) and mid['stats']==digest(stats[:j]) and mid['soft']==digest(u[:j]),'midpoint evidence');check(rows[0]['model']==c.weights(m.state_dict()) and len(hist)==len(u)==p['steps'],'terminal identity')
    used,count=st.clock(d/'clock',b);ledger={t.name:read(t) for t in (d/'clock').iterdir()};check(count==3 and len(ledger)==6,'all reservations closed');v=read(d/'done.json');check(v==dict(name=name,binding=b,initial=s['initial'][key],trace=digest(hist),steps=p['steps'],soft=digest(u),model=rows[0]['model'],history=prev_hash,midpoint=sha256(d/'midpoint.json'),charged_s=used),'finished arm')
    return dict(records=rows,midpoint=mid,done=v,done_hash=sha256(d/'done.json'),ledger=ledger,mean_soft_ce=float(np.mean([x[0] for x in stats])))

def admission(root,s):
    saved=len(list(root.glob('*/step-*/state.pt')));check(0<=saved<=4,'state count');need=s['spare']+s['transfers']+s['incidentals']+(4-saved)*s['state_cap'];free=shutil.disk_usage(root).free;check(free>=need,'space guard');return free,need

def queue(a,s,fit):
    root=a.out/'arms';root.mkdir(exist_ok=True);check({x.name for x in root.iterdir()}<=set(ORDER),'prior folders');ex={};new=0
    for j,name in enumerate(ORDER):
        d=root/name
        if not (d/'done.json').exists():
            check(a.stage=='fit' and not any((root/k).exists() for k in ORDER[j+1:]) and not d.exists(),'incomplete or out of order; stop')
            if new>=a.limit:return None
            free,need=admission(root,s);print('next',name,free,need,flush=True);train(d,name,a,s,fit);new+=1
        ex[name]=inspect(d,name,a,s,fit)
    check(len({v['done']['model'] for v in ex.values()}|{v['model'] for v in s['controls'].values()})==6,'distinct endpoints');return dict(protocol=a.pin,targets=a.targets,arms=ex)

def freeze(pin,ex):return dict(prev.freeze(pin,ex),targets=ex['targets'])

def parser():
    p=prev.parser();p.add_argument('--targets');return p

def location(a):
    prev.location(a);o=a.out.resolve()
    for p in (HERE,Path(linear.__file__).parent):
        d=p.resolve();check(d!=o and o not in d.parents and d not in o.parents,'source overlap')

def execute(a):
    location(a);check(not a.out.exists() if a.stage=='lock' else (a.out/'protocol.json').exists(),'fresh lock')
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'scores').exists(),'already frozen');s,fit,_=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(s));print('protocol',sha256(a.out/'protocol.json'));return
        package(a,s)
        if a.stage=='targets':
            check(not (a.out/'arms').exists() and not (a.out/'inner').exists() and not (a.out/'targets.json').exists(),'targets already started');admission(a.out/'arms' if (a.out/'arms').exists() else a.out,s);targets(a,s,fit,True);return
        check(a.targets,'target hash required');targets(a,s,fit,False)
        if a.stage=='fit':check(type(a.limit) is int and 1<=a.limit<=4 and not all((a.out/'arms'/k/'done.json').exists() for k in ORDER),'completed or limit')
        else:check(a.stage=='freeze','stage')
        ex=queue(a,s,fit)
        if a.stage=='freeze':fc.bind(a.out/'execution.json',ex);save_new(a.out/'freeze.json',encoded(freeze(a.pin,ex)));print('execution',sha256(a.out/'execution.json'),'freeze',sha256(a.out/'freeze.json'))
if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','targets','fit','freeze'));p.add_argument('--limit',type=int);a=p.parse_args();fc.cpu(2);execute(a)

"""New isolated fit queue. Depends on immutable PR54 encoding, batching and checkpoint helpers."""
from pathlib import Path
import time,math,shutil,os,argparse,hashlib
from zipfile import ZipFile
import numpy as np
import torch
from torch.nn import functional as F
import net_study as st
import net_eval as ne
from net_study import fc,c,check,read,encoded,save_new,sha256,digest
from families import construct,weight_hash

HERE=Path(__file__).resolve().parent
PINS={'protocol':'4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f',
'execution':'2ab0523f2daf1eb15dfa5d8519aefb3695b6ce48a5dd9198db75936df3c73d2e',
'freeze':'5676565a3c83a56bfa965ee201e73a0dcfe5ac552b084cd1546966f3726cdd01',
'report':'fcf2f4ca03cfd026f4ed5b2931efd89bf91a6e7aa2807530348f07ddc65ad38b',
'audit':'cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab',
'marker':'3268c467e11e0ed57d7082d7232f8839586463c43fb5508cfc4032f927812839',
'receipt':'fc938d31c18440b279f83c7e6c58c002f05f5bbdd6422949d30b6dea7af747c9'}
ORDER=('601-family','601-rotated','607-rotated','607-family');METHODS=('family','rotated');OLD='matched_block'
CODE=('DESIGN.md','families.py','feasibility.json','fw.py','fw_eval.py','test_family.py')
DESIGN='0574142a0c6e103bb8a9dc5425724d4c88051458a5625a05a6ef976947731caf'
FEAS='168876a750704c4eba9cf80cf2bd4ee6cfec92c119d2fd96011a7b9173629da2'
SEEDS=(601,607);DRAW=20000;RNG=20270106

def nameparse(name):
    check(name in ORDER,'arm ID');s,v=name.split('-');return int(s),v

def oldname(s):return f'0-{s}-matched_block'

def previous(folder):
    return {k:read(c.prior.pin(folder/(k+'.json'),pin)) for k,pin in PINS.items()}

def compatible(s,a):
    folds=s['folds'];ok=[k for k,t in enumerate(folds) if t['methods'][OLD]['exposed_phrases_left']==0 and t['methods'][OLD]['fit_hash']==a['folds'][k]['methods']['purged']['fit_hash']]
    check(ok==[0] and len(folds)==len(a['folds'])==5 and [x['methods'][OLD]['exposed_phrases_left'] for x in folds]==[0,2,2,1,1],'unique fully purged fold')

def inputs(cache,prior,s):
    roots,ry,folds,words,labels=c.prior.load(cache);p=c.make_fold(roots,ry,folds,words,labels,0,prior['folds'][0]);check(p['proof']==s['folds'][0],'fold binding')
    ix=p['pair'][OLD];m=len(roots);q=p['query'];check(set(ix).isdisjoint(q) and len(q)==1175 and len(ix)==56863,'query exclusion')
    rows=[roots[j] if j<m else words[j-m] for j in ix];masks=[j<m for j in ix];check(not set(rows).intersection(roots[i] for i in q),'root disjointness')
    w,info=construct(rows,masks,p['labels']);check(info==read(c.prior.pin(HERE/'feasibility.json',FEAS)),'unchanged weights')
    # Only the isolated evaluation function can consume the fourth return value.
    fit=dict(ids=ix,x=[[101,*z,102] for z in rows],lens=p['lengths'],y=p['labels'],weights=w)
    return fit,info,q,([[101,*roots[i],102] for i in q],[int(ry[i]) for i in q])

def prepare(a):
    import cpu_sentiment.repr_model as rm
    old=previous(a.previous);s=old['protocol'];c.prior.pin(HERE/'DESIGN.md',DESIGN);c.prior.pin(Path(c.prior.__file__),s['prior_source']);audit=read(c.prior.pin(c.prior.HERE/'aggregate.json',s['prior']));compatible(s,audit)
    check(s['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and s['runtime']==fc.runtime() and s['arch']==c.ARCH and s['seeds']==list(SEEDS) and s['epochs']==c.EPOCHS==4 and s['batch']==c.BATCH==192,'pinned environment')
    check({x.name:sha256(x) for x in Path(rm.__file__).parent.glob('*.py')}==read(c.prior.pin(a.cache/'lock.json',s['cache_lock']))['sources']['pr27_source'],'PR27 identity')
    for mod in (st,c,ne):c.prior.pin(Path(mod.__file__),s['source'][Path(mod.__file__).name])
    for mod in (fc,st.engine):c.prior.pin(Path(mod.__file__),s['execution_helpers'][Path(mod.__file__).stem])
    check(old['execution']['protocol']==old['freeze']['protocol']==old['audit']['protocol']==PINS['protocol'] and old['audit']['report']==PINS['report'] and old['audit']['receipt']==PINS['receipt'] and old['receipt']['marker']==PINS['marker'],'previous links')
    fit,info,q,held=inputs(a.cache,audit,s);plans={};controls={}
    for seed in SEEDS:
        key=str(seed);p=plans[key]=s['plans']['0-'+key];check(p['steps']==1188 and p['checkpoints']==[594,1188] and p['epoch_digests']==[digest(c.batches(fit['lens'],0,seed,e)) for e in range(4)],'schedule')
        model,opt=c.construct(seed);check(c.weights(model.state_dict())==s['initial'][key] and sum(x.numel() for x in model.parameters())==s['parameters'],'pristine start');del model,opt
        n=oldname(seed);f=old['freeze']['arms'][n];ex=old['execution']['arms'][n];check(f==ex['done'] and f['initial']==s['initial'][key] and f['trace']==ex['records'][-1]['trace'],'prior model')
        controls[key]=dict(name=n,model=f['model'],cache=old['receipt']['caches'][n],prefixes=[{k:z[k] for k in ('step','trace','rng')} for z in ex['records']])
    spec=dict(name='fit-family-weight-v1',base=s['base'],source={k:sha256(HERE/k) for k in CODE},parent=PINS,sparse=s['prior'],runtime=s['runtime'],sample=s['folds'][0],weighting=info,arch=s['arch'],parameters=s['parameters'],
        initial=s['initial'],plans=plans,controls=controls,order=list(ORDER),updates=4752,batch=c.BATCH,epochs=c.EPOCHS,peak_lr=c.RATE,decay=c.DECAY,smoothing=c.SMOOTH,
        cap=st.CAP,reservation=st.WINDOW,state_cap=st.MAX_BYTES,spare=st.RESERVE,transfers=112000000,incidentals=15000000,
        primary='family_minus_rotated',rng=RNG,draws=DRAW,gate_net=12,original_dev_opened=False,original_test_opened=False,teacher_supervision=False,nominee='unchanged seed201',scope='Exploratory training fold 0. Pretrained WordPiece vocabulary only. No official validation or promotion.')
    return spec,fit,(q,held)

def step(model,opt,seq,y,w,j,total):
    ids,mask=c.batchize(seq);t=torch.tensor(y,dtype=torch.long);lr=c.rate(j,total);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);pre=c.tensorhash(torch.get_rng_state())
    coef=torch.as_tensor(w,dtype=torch.float32);check(coef.shape==t.shape and torch.isfinite(coef).all() and (coef>0).all(),'loss weights')
    per=F.cross_entropy(model(ids,mask),t,label_smoothing=c.SMOOTH,reduction='none');loss=(per*coef).mean();check(torch.isfinite(loss),'loss');loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    post=c.tensorhash(torch.get_rng_state());check(pre!=post,'dropout');return digest([pre,post,j,lr,c.tensorhash(t),c.tensorhash(mask)]),[float(loss.detach()),float(norm),lr]

def bind(pin,name,s):
    seed,mode=nameparse(name);return digest(dict(protocol=pin,name=name,slots=s['sample']['methods'][OLD]['ordered_hash'],weights=s['weighting']['digests'][mode],schedule=s['plans'][str(seed)]['epoch_digests']))

def verify_data(fit,s,mode):
    t=s['sample'];rows=fit['x'];w=fit['weights'][mode];check(len(rows)==len(fit['y'])==len(fit['lens'])==len(w)==t['methods'][OLD]['n'] and c.arrayhash(fit['ids'])==t['methods'][OLD]['ordered_hash'],'slot order')
    check([len(x) for x in rows]==fit['lens'] and c.arrayhash(fit['lens'])==t['lengths_digest'] and c.arrayhash(fit['y'])==t['labels_digest'],'slot shape or labels');check(weight_hash(w)==s['weighting']['digests'][mode] and np.isfinite(w).all() and np.min(w)>0,'weight drift')

def trace_check(rows,control):
    check(len(rows)<=2 and all({k:r[k] for k in ('step','trace','rng')}==control['prefixes'][i] for i,r in enumerate(rows)),'historical trace')

def train(folder,name,pin,s,fit,segments=2):
    check(not (folder/'done.json').exists() and segments in (1,2),'arm complete or limits');seed,mode=nameparse(name);key=str(seed);plan=s['plans'][key];control=s['controls'][key];b=bind(pin,name,s);folder.mkdir(exist_ok=True);cl=folder/'clock'
    with st.reserve(cl,b):
        verify_data(fit,s,mode);model,opt=c.construct(seed);check(c.weights(model.state_dict())==s['initial'][key],'wrong start');model.train();rows,prev=st.records(folder,b,plan);trace_check(rows,control);hist,stats=st.restore(folder,b,model,opt,plan,rows)
    for i,end in enumerate(plan['checkpoints'][len(rows):len(rows)+segments],start=len(rows)):
        with st.reserve(cl,b) as deadline:
            t=time.monotonic();proc=time.process_time()
            for epoch in range(len(hist)//plan['per_epoch'],end//plan['per_epoch']):
                batches=c.batches(fit['lens'],0,seed,epoch);check(digest(batches)==plan['epoch_digests'][epoch],'epoch');c.epoch_seed(0,seed,epoch)
                for ids in batches:
                    check(time.monotonic()+3<deadline,'segment limit');r,vals=step(model,opt,[fit['x'][j] for j in ids],[fit['y'][j] for j in ids],fit['weights'][mode][ids],len(hist),plan['steps']);hist.append(r);stats.append(vals)
            expected=control['prefixes'][i];check(expected==dict(step=len(hist),trace=digest(hist),rng=c.tensorhash(torch.get_rng_state())) and len(hist)==end,'matched prefix');prev=st.write(folder,b,prev,model,opt,hist,stats,plan,t,proc)
        print('commit',name,end,round(st.clock(cl,b)[0],6),flush=True)
    if len(hist)==plan['steps']:
        done=dict(name=name,binding=b,initial=s['initial'][key],steps=len(hist),trace=digest(hist),model=c.weights(model.state_dict()),history=prev,charged_s=st.clock(cl,b)[0]);save_new(folder/'done.json',encoded(done));print('done',name,sha256(folder/'done.json'),flush=True)

def inspect(folder,name,pin,s):
    seed,mode=nameparse(name);key=str(seed);plan=s['plans'][key];b=bind(pin,name,s);rows,prev=st.records(folder,b,plan);trace_check(rows,s['controls'][key]);check(len(rows)==2,'both states required');past=[];oldstats=[]
    for i in range(1,3):
        model,opt=c.construct(seed);check(c.weights(model.state_dict())==s['initial'][key],'start');hist,stats=st.restore(folder,b,model,opt,plan,rows[:i]);check(hist[:len(past)]==past and stats[:len(oldstats)]==oldstats,'prefix content');past=hist;oldstats=stats;del model,opt
    used,count=st.clock(folder/'clock',b);ledger={p.name:read(p) for p in (folder/'clock').iterdir() if not p.name.startswith('.pending-')};check(len(ledger)<=2*count,'clock entries')
    done=read(folder/'done.json');check(done==dict(name=name,binding=b,initial=s['initial'][key],steps=plan['steps'],trace=digest(hist),model=rows[-1]['model'],history=prev,charged_s=used),'done mismatch')
    return dict(records=rows,done=done,done_hash=sha256(folder/'done.json'),ledger=ledger)

def admission(folder,s):
    saved=len(list(folder.glob('*/step-*/state.pt')));check(0<=saved<=8,'states');need=s['spare']+s['transfers']+s['incidentals']+(8-saved)*s['state_cap'];free=shutil.disk_usage(folder).free;check(free>=need,'free space');return free,need

def queue(a,s,fit):
    root=a.out/'arms';root.mkdir(exist_ok=True);check({d.name for d in root.iterdir()}<=set(ORDER),'arm directories');ex={};new=0
    for i,name in enumerate(ORDER):
        folder=root/name
        if not (folder/'done.json').exists():
            check(a.stage=='fit' and not any((root/v).exists() for v in ORDER[i+1:]),'incomplete freeze or out of order')
            if new>=a.limit:return None
            free,required=admission(root,s);print('next',name,free,required,flush=True);train(folder,name,a.pin,s,fit);new+=1
        ex[name]=inspect(folder,name,a.pin,s)
    check(len({v['done']['model'] for v in ex.values()}|{q['model'] for q in s['controls'].values()})==6,'duplicate models')
    return dict(protocol=a.pin,arms=ex)

def package(a,s):
    check(a.pin and a.package and a.package_sha,'archive required');check(c.prior.pin(a.out/'protocol.json',a.pin).read_bytes()==encoded(s),'protocol mismatch')
    with ZipFile(c.prior.pin(a.package,a.package_sha)) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==encoded(s),'published protocol')
        for k in CODE:check(z.read('family-weight/'+k)==(HERE/k).read_bytes(),'published code')

def parser():
    p=st.parser();p.add_argument('--previous',required=True,type=Path);return p

def location(a):
    st.location(a);o=a.out.resolve()
    for f in [HERE,a.previous,Path(c.__file__).parent]:
        u=f.resolve();check(u!=o and u not in o.parents and o not in u.parents,'overlap')

def freeze(pin,ex):return dict(protocol=pin,execution=hashlib.sha256(encoded(ex)).hexdigest(),models={k:v['done']['model'] for k,v in ex['arms'].items()},original_dev_opened=False,original_test_opened=False)

def execute(a):
    location(a);check(not a.out.exists() if a.stage=='lock' else (a.out/'protocol.json').exists(),'authority')
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'scores').exists(),'already frozen');s,fit,_=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(s));print('lock',sha256(a.out/'protocol.json'));return
        package(a,s)
        if a.stage=='fit':check(isinstance(a.limit,int) and 1<=a.limit<=4 and not all((a.out/'arms'/k/'done.json').exists() for k in ORDER),'finished or limit')
        else:check(a.stage=='freeze','stage')
        ex=queue(a,s,fit)
        if a.stage=='freeze':
            fc.bind(a.out/'execution.json',ex);save_new(a.out/'freeze.json',encoded(freeze(a.pin,ex)));print('execution',sha256(a.out/'execution.json'),'freeze',sha256(a.out/'freeze.json'))

if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','fit','freeze'));p.add_argument('--limit',type=int);a=p.parse_args();fc.cpu(2);execute(a)

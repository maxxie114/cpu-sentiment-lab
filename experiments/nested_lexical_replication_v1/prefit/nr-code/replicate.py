"""Purged folds 1–4 only. Generate fresh targets, fit matched triplets and freeze all new students."""
from pathlib import Path
from zipfile import ZipFile
import argparse,time,math,os,hashlib,shutil
import numpy as np
import torch
import components as cc
import transfer as tr
import linear as l
import net_study as st
import net_eval as ne
from net_study import c,fc,check,sha256,read,digest,encoded,save_new

HERE=Path(__file__).resolve().parent
CODE=('DESIGN.md','rosters.json','rosters.py','replicate.py','rep_eval.py','test_rep.py')
PILOT='4f1e018afe57c616a93b3914460b83d3a419cbb28aa8828e2647c41e105e2551'
PARENT='4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f'
LEX='fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba'
DESIGN='cc4dbcafb9288a81e3a3e727303b915a060b9e7af425dc547e5e6416d5a5d3bb'
ROSTERS='154cb7c81b98e2a8c12b5247634be71f0e8f682d56eb9bf40594d81c3e645df1'
FOLDS=(1,2,3,4);SEEDS=(601,607);MODES=('aligned','rotated','uniform');RNG=20270110;DRAWS=20000

def names():
    out=[]
    for k in FOLDS:
        for j,s in enumerate(SEEDS):
            v=MODES if j==0 else MODES[::-1];t=(k-1)%3;out.extend(f'{k}-{s}-{m}' for m in (v[t:]+v[:t]))
    return tuple(out)
ORDER=names()

def split(name):
    check(name in ORDER,'arm name');k,s,m=name.split('-');return int(k),int(s),m

def subplan(s,k):return s['folds'][str(k)]

def getplan(s,k,seed):
    a=subplan(s,k)['schedules'][str(seed)];return dict(steps=a['updates'],per_epoch=a['per_epoch'],epoch_digests=a['passes'],checkpoints=[a['updates']])

def eligibility(s,old,roster,k):
    check(k in FOLDS and roster['fold']==k and old['fold']==k and roster['queries']==old['query_count']==s['n_query'],'outer fold')
    b=old['methods']['matched_block'];u=s['methods']['purged'];check(u['fit_hash']==roster['fit_hash']!=b['fit_hash'] and u['n_fit']==roster['fit'] and b['n']-u['n_fit']==b['exposed_phrases_left']==roster['extra_drops']==(2,2,1,1)[k-1],'purge')

def construct(rows,ref,old,plan,k,withheld=False):
    roots,y,folds,words,labels=rows;n=len(roots);allrows=roots+words;v=c.make_fold(*rows,k,ref['folds'][k]);prior=old['folds'][k];check(v['proof']==prior,'previous roster');eligibility(ref['folds'][k],prior,plan,k)
    q=v['query'];queries=[roots[i] for i in q];ex,hits=c.prior.exposed(queries,words);check((ex,hits)==c.prior.trie_check(queries,words),'span matches')
    ids=[i for i in v['pair']['matched_block'] if i<n or i-n not in ex];direct=[i for i,t in enumerate(folds) if t!=k]+[n+j for j in range(len(words)) if j not in ex]
    check(len(ids)==len(set(ids))==plan['fit'] and sorted(ids)==direct and cc.digest(direct)==plan['fit_hash'] and cc.digest(ids)==plan['ordered_hash'] and set(ids).isdisjoint(q),'full outer exclusion')
    check(len(q)==plan['queries'] and cc.digest(q)==plan['query_hash']==prior['query_indices'],'query order');tokens=[allrows[i] for i in ids];isroot=[i<n for i in ids];gold=[int(y[i]) if i<n else labels[i-n] for i in ids];lens=[len(w)+2 for w in tokens];inner,parts=cc.split(tokens);order,rot=cc.rotate(tokens,isroot,gold,inner)
    check(parts==plan['inner'] and rot==plan['rotation'],'inner plan');check(not set(tokens)&set(queries),'exact repeat')
    for seed in SEEDS:
        p=plan['schedules'][str(seed)];check(p['per_epoch']==math.ceil(len(ids)/192) and p['updates']==4*p['per_epoch'] and p['passes']==[digest(c.batches(lens,k,seed,e)) for e in range(4)],'planned order')
    fit=dict(ids=ids,x=[[101,*t,102] for t in tokens],roles=isroot,lens=lens,y=gold,inner=inner,order=order)
    shape=dict(**plan,labels_digest=cc.digest(gold),lengths_digest=cc.digest(lens),role_digest=cc.digest(isroot),positions=sum(lens),fit_roots=sum(isroot),token_commitment=digest(tokens))
    return shape,fit,(q,([[101,*t,102] for t in queries],[int(y[i]) for i in q]) if withheld else None)

def prepare(a):
    import cpu_sentiment.repr_model as rm
    pin=c.prior.pin;old=read(pin(a.student,PARENT));pilot=read(pin(a.pilot,PILOT));lex=read(pin(a.lexical,LEX));ref=read(pin(c.prior.HERE/'aggregate.json',old['prior']));pin(HERE/'DESIGN.md',DESIGN);structure=read(pin(HERE/'rosters.json',ROSTERS))
    check(old['base']==lex['base']==pilot['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and old['prior']==pilot['sparse']==lex['prior'] and pilot['lexical_protocol']==LEX and pilot['parent']['protocol']==PARENT,'lineage')
    check(old['runtime']==pilot['runtime']==fc.runtime() and old['initial']==pilot['initial'] and c.ARCH==old['arch']==pilot['arch'] and tr.MIX==pilot['lexical_fraction']==.35 and c.SMOOTH==.035 and c.EPOCHS==4 and c.BATCH==192 and l.ALPHA==.25,'methods')
    check({p.name:sha256(p) for p in Path(rm.__file__).parent.glob('*.py')}==read(pin(a.cache/'lock.json',old['cache_lock']))['sources']['pr27_source'],'PR27')
    for mod in (st,c,ne):pin(Path(mod.__file__),old['source'][Path(mod.__file__).name])
    for mod in (fc,st.engine):pin(Path(mod.__file__),old['execution_helpers'][Path(mod.__file__).stem])
    pin(Path(c.prior.__file__),old['prior_source']);pin(Path(l.__file__),lex['source']['linear.py']);pin(Path(tr.__file__),pilot['source']['transfer.py']);pin(Path(cc.__file__),pilot['source']['components.py']);timing=read(pin(Path(tr.__file__).parent/'timing.json',pilot['source']['timing.json']))
    check(1.5*timing['projected_s']*1196/1188+12<=180 and .75*timing['projected_s']*1196/1188+10<=90 and timing['peak_mib']<1200 and timing['state_bytes']<13500000,'pilot budget')
    for seed in SEEDS:
        m,opt=c.construct(seed);check(c.weights(m.state_dict())==old['initial'][str(seed)] and sum(t.numel() for t in m.parameters())==1062786,'pristine start');del m,opt
    data=c.prior.load(a.cache);folds={};fits={};omitted={};seen=set();scoring=a.stage in ('score','audit')
    for k,plan in zip(FOLDS,structure['remaining_folds']):
        shape,fit,(q,held)=construct(data,ref,old,plan,k,scoring);check(not set(q)&seen,'outer query reuse');seen.update(q);folds[str(k)]=shape;fits[k]=fit
        if scoring:omitted[k]=(q,held)
    check(seen==set(np.flatnonzero(data[2]!=0)) and len(seen)==4872 and len(fits)==4 and len(ORDER)==24 and sum(p['updates']*3 for v in folds.values() for p in v['schedules'].values())==structure['steps']==28536,'replication size')
    s=dict(name='nested-student-replication-v1',pilot=PILOT,student=PARENT,sparse=old['prior'],lexical=LEX,base=old['base'],runtime=old['runtime'],source={k:sha256(HERE/k) for k in CODE},initial=old['initial'],arch=c.ARCH,parameters=1062786,lexical_fraction=tr.MIX,smoothing=c.SMOOTH,batch=c.BATCH,epochs=c.EPOCHS,peak_lr=c.RATE,decay=c.DECAY,folds=folds,order=list(ORDER),seeds=list(SEEDS),queries=4872,updates=28536,inner_fits=20,cap=st.CAP,reservation=st.WINDOW,state_cap=st.MAX_BYTES,spare=1000000000,transfers=13500000,incidentals=32000000,gate_net=98,gate_folds=3,primary='aligned_minus_rotated',draws=DRAWS,rng=RNG,pretrained_teacher=False,lexical_supervision=True,original_dev_opened=False,original_test_opened=False,nominee='unchanged seed201',scope='Standalone Transformers on training folds 1–4 only. Neither an independent benchmark nor a release decision.')
    return s,fits,omitted

def package(a,s):
    check(a.pin and a.package and a.package_sha,'archive pins');check(c.prior.pin(a.out/'protocol.json',a.pin).read_bytes()==encoded(s),'protocol drift')
    with ZipFile(c.prior.pin(a.package,a.package_sha)) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==encoded(s),'archive lock')
        for k in CODE:check(z.read('nr-code/'+k)==(HERE/k).read_bytes(),'source drift')

def adapt(v):
    # Compatibility with PR64's parser; the ordered digest here is the NEW purged fit.
    return dict(structure=dict(components=v['inner'],rotation=v['rotation']),sample=dict(methods={'matched_block':dict(ordered_hash=v['ordered_hash'])},labels_digest=v['labels_digest']))

def target_panel(a,s,fits,create=False):
    parent=a.out/'teachers';seal=a.out/'targets.json';out={}
    if create:parent.mkdir()
    else:check(a.targets and parent.is_dir(),'target seal required');prior=read(c.prior.pin(seal,a.targets))
    for k in FOLDS:
        z=subplan(s,k);fit=fits[k];key=digest(dict(protocol=a.pin,fold=k,ordered=z['ordered_hash']));d=parent/str(k)
        if create:print('outer',k,flush=True)
        t,r=tr.inner_scores(d,fit,adapt(z),key,create);check(r['summary']['pass_variation'],'variation');out[str(k)]=r;fit['targets']=t;fit['seal']=r['summary']
    check({z.name for z in parent.iterdir()}=={str(k) for k in FOLDS},'teacher folders');record=dict(protocol=a.pin,folds=out)
    if create:save_new(seal,encoded(record));print('targets',sha256(seal),flush=True)
    else:check(record==prior,'target panel changed')
    return record

def admission(root,s):
    saved=len(list(root.glob('*/step-*/state.pt')));check(0<=saved<=len(s['order']),'states');need=s['spare']+s['incidentals']+s['transfers']+(len(s['order'])-saved)*s['state_cap'];free=shutil.disk_usage(root).free;check(free>=need,'disk margin');return free,need

def method_tag(fit,mode):return 'gold-smoothing-0.035' if mode=='uniform' else fit['seal']['digests'][mode]

def binding(name,a,s,fit):
    k,seed,mode=split(name);plan=subplan(s,k);return digest(dict(protocol=a.pin,targets=a.targets,arm=name,method=method_tag(fit,mode),ordered=plan['ordered_hash'],passes=plan['schedules'][str(seed)]['passes']))

def init(name,s,fit):
    k,seed,mode=split(name);v=subplan(s,k);check(cc.digest(fit['ids'])==v['ordered_hash'] and cc.digest(fit['y'])==v['labels_digest'] and cc.digest(fit['lens'])==v['lengths_digest'] and [len(x) for x in fit['x']]==fit['lens'],'slot drift')
    check(len(fit['ids'])==v['fit']==len(fit['y'])==len(fit['x']) and digest([tuple(x[1:-1]) for x in fit['x']])==v['token_commitment'],'token identity')
    if mode!='uniform':
        p=fit['targets'][mode];check(len(p)==v['fit'] and l.bytes_hash(p,'<f4')==method_tag(fit,mode) and np.isfinite(p).all() and min(p)>=0 and max(p)<=1,'probabilities')
    model,opt=c.construct(seed);check(c.weights(model.state_dict())==s['initial'][str(seed)],'random start');return model,opt

def expected(fit,k,seed,mode):
    gold=torch.tensor(fit['y'],dtype=torch.long);w=gold
    if mode!='uniform':w=(1-tr.MIX)*((1-c.SMOOTH)*gold.float()+.5*c.SMOOTH)+tr.MIX*torch.from_numpy(fit['targets'][mode])
    return [c.tensorhash(w[b]) for e in range(4) for b in c.batches(fit['lens'],k,seed,e)]

def train(d,name,a,s,fit,ref):
    check(not d.exists(),'no restart');k,seed,mode=split(name);plan=getplan(s,k,seed);b=binding(name,a,s,fit);d.mkdir();cl=d/'clock'
    with st.reserve(cl,b):
        model,opt=init(name,s,fit);model.train();history=[];stats=[];stream=[];predetermined=expected(fit,k,seed,mode);check(len(predetermined)==plan['steps'],'target plan')
    for stage in (0,1):
        with st.reserve(cl,b) as deadline:
            tic=time.monotonic();cpu=time.process_time()
            for epoch in (2*stage,2*stage+1):
                layout=c.batches(fit['lens'],k,seed,epoch);check(digest(layout)==plan['epoch_digests'][epoch],'schedule');c.epoch_seed(k,seed,epoch)
                for ids in layout:
                    check(time.monotonic()+3<deadline,'time guard');j=len(history);x=[fit['x'][i] for i in ids];y=[fit['y'][i] for i in ids]
                    if mode=='uniform':r,z=c.step(model,opt,x,y,j,plan['steps']);v=c.tensorhash(torch.tensor(y,dtype=torch.long))
                    else:r,z,v=tr.step(model,opt,x,y,fit['targets'][mode][ids],j,plan['steps'])
                    check(v==predetermined[j] and (ref is None or r==ref[j]),'paired stochastic or target stream');history.append(r);stats.append(z);stream.append(v)
            n=len(history);check(n==2*(stage+1)*plan['per_epoch'],'step boundary');header=dict(step=n,trace=digest(history),rng=c.tensorhash(torch.get_rng_state()),binding=b,stats=digest(stats))
            if stage==0:
                mid=dict(**header,target=digest(stream),model=c.weights(model.state_dict()),wall_s=time.monotonic()-tic,cpu_s=time.process_time()-cpu,peak_mib=tr.rss_mb());save_new(d/'midpoint.json',encoded(mid))
            else:prev=st.write(d,b,None,model,opt,history,stats,plan,tic,cpu)
        print('trace' if stage==0 else 'commit',name,n,round(st.clock(cl,b)[0],6),flush=True)
    done=dict(name=name,binding=b,steps=n,initial=s['initial'][str(seed)],trace=digest(history),target=digest(stream),history=prev,midpoint=sha256(d/'midpoint.json'),model=c.weights(model.state_dict()),charged_s=st.clock(cl,b)[0]);save_new(d/'done.json',encoded(done));print('done',name,sha256(d/'done.json'),flush=True)

def inspect(d,name,a,s,fit):
    k,seed,mode=split(name);b=binding(name,a,s,fit);plan=getplan(s,k,seed);mid=read(d/'midpoint.json');rows,prev=st.records(d,b,plan);check(len(rows)==1,'terminal state');m,opt=init(name,s,fit);hist,stats=st.restore(d,b,m,opt,plan,rows);sequence=expected(fit,k,seed,mode);n=mid['step']
    check(mid['binding']==b and 2*n==plan['steps']==len(sequence)==len(hist) and mid['trace']==digest(hist[:n]) and mid['target']==digest(sequence[:n]) and mid['stats']==digest(stats[:n]),'partial evidence');check(c.weights(m.state_dict())==rows[0]['model'],'terminal model')
    used,count=st.clock(d/'clock',b);clock={p.name:read(p) for p in (d/'clock').iterdir()};check(count==3 and len(clock)==6,'ledger');q=read(d/'done.json');check(q==dict(name=name,binding=b,steps=plan['steps'],initial=s['initial'][str(seed)],trace=digest(hist),target=digest(sequence),history=prev,midpoint=sha256(d/'midpoint.json'),model=rows[0]['model'],charged_s=used),'completion')
    return dict(midpoint=mid,terminal=rows[0],done=q,done_hash=sha256(d/'done.json'),ledger=clock),hist

def queue(a,s,fits):
    root=a.out/'arms';root.mkdir(exist_ok=True);check({d.name for d in root.iterdir()}<=set(ORDER),'unknown folder');ex={};refs={};new=0
    for j,name in enumerate(ORDER):
        d=root/name;k,seed,mode=split(name);fit=fits[k];key=(k,seed)
        if not (d/'done.json').exists():
            check(a.stage=='fit' and not d.exists() and not any((root/z).exists() for z in ORDER[j+1:]),'missing, partial or out-of-order arm')
            if new>=a.limit:return None
            free,need=admission(root,s);print('next',name,free,need,flush=True);train(d,name,a,s,fit,refs.get(key));new+=1
        record,hist=inspect(d,name,a,s,fit);check(hist==refs.setdefault(key,hist),'unequal step trace');ex[name]=record
    check(len({r['done']['model'] for r in ex.values()})==len(ORDER),'distinct endpoints')
    for k,seed in refs:
        for label in ('terminal','midpoint'):
            vals=[ex[f'{k}-{seed}-{v}'][label] for v in MODES];check(len({(t['trace'],t['rng']) for t in vals})==1,'prefix streams')
    return dict(protocol=a.pin,targets=a.targets,arms=ex)

def freeze(pin,ex):return dict(protocol=pin,targets=ex['targets'],execution=hashlib.sha256(encoded(ex)).hexdigest(),models={k:r['done']['model'] for k,r in ex['arms'].items()},original_dev_opened=False,original_test_opened=False)

def parser():
    p=argparse.ArgumentParser()
    for n in ['cache','student','pilot','lexical','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin');p.add_argument('--targets');p.add_argument('--package',type=Path);p.add_argument('--package-sha');return p

def location(a):
    o=a.out.resolve();check(a.out.absolute()==o,'canonical')
    for t in [HERE,a.cache,a.pilot.parent,a.student.parent,a.lexical.parent,c.prior.HERE]:
        d=t.resolve();check(o!=d and o not in d.parents and d not in o.parents,'overlap')

def execute(a):
    location(a);check(not a.out.exists() if a.stage=='lock' else (a.out/'protocol.json').exists(),'authority')
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'scores').exists(),'frozen study');s,fits,_=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(s));print('protocol',sha256(a.out/'protocol.json'));return
        package(a,s)
        if a.stage=='targets':
            check(not (a.out/'arms').exists() and not (a.out/'teachers').exists() and not (a.out/'targets.json').exists(),'prior targets');admission(a.out,s);target_panel(a,s,fits,True);return
        target_panel(a,s,fits)
        if a.stage=='fit':check(type(a.limit) is int and 1<=a.limit<=len(ORDER) and not all((a.out/'arms'/name/'done.json').exists() for name in ORDER),'limit or complete')
        else:check(a.stage=='freeze','stage')
        ex=queue(a,s,fits)
        if a.stage=='freeze':fc.bind(a.out/'execution.json',ex);save_new(a.out/'freeze.json',encoded(freeze(a.pin,ex)));print('execution',sha256(a.out/'execution.json'),'freeze',sha256(a.out/'freeze.json'))
if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','targets','fit','freeze'));p.add_argument('--limit',type=int);a=p.parse_args();fc.cpu(2);execute(a)

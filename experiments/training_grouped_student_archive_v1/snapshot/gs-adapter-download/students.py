"""Shared execution path for all triplets. No arbitrary arm selection or midpoint resume."""
import time,math,os
from pathlib import Path
import numpy as np
import contracts as c,guard as g
from guard import check,digest,tag,save,read,filehash,exact,FOLDS,SEEDS,MODES,names


def split(name):
    check(name in names(),'unplanned arm');k,s,v=name.split('-');return int(k),int(s),v

def supervision(rt,t,mode):
    torch=rt.torch;check(mode in MODES,'policy');gold=torch.tensor(t['y'],dtype=torch.long)
    if mode=='uniform':return gold,'gold-smoothing-0.035'
    a=t['targets'][mode];check(a.dtype==np.float32 and a.shape==tuple(gold.shape) and np.isfinite(a).all() and np.all((0<=a)&(a<=1)),'target array')
    key=rt.lin.bytes_hash(a,'<f4');check(key==t['seal']['digests'][mode],'target seal')
    return .65*(.965*gold.float()+.0175)+.35*torch.from_numpy(a),key

def arm_key(t,name,run,targets,initial):
    k,seed,mode=split(name);m=t['meta'];check(k==m['block'],'block binding')
    supervision_key='gold-smoothing-0.035' if mode=='uniform' else t['seal']['digests'][mode]
    return digest(dict(run=run,targets=targets,arm=name,roster=digest(m),passes=m['schedules'][str(seed)]['epoch_digests'],supervision=supervision_key,initial=initial[str(seed)]))

def layout(rt,t,name,run,targets):
    k,seed,mode=split(name);m=t['meta'];core=rt.core;plan=m['schedules'][str(seed)]
    check(k==m['block'] and m['fit']==tag(t['ids']) and m['reference_digest']==tag(t['y']) and m['lengths']==tag(t['lens']) and m['roles']==tag(t['roles']),'roster drift')
    check(len(t['ids'])==len(t['y'])==len(t['x'])==m['n'] and [len(x) for x in t['x']]==t['lens'] and all(row[0]==101 and row[-1]==102 for row in t['x']) and digest([row[1:-1] for row in t['x']])==m['content_digest'],'slot contents')
    check(t['seal']['pass_variation'] and c.variation(m['n'],t['seal']['changed'],t['seal']['mean_abs_change']),'target quality')
    check(plan['steps']==4*math.ceil(m['n']/192)==4*plan['per_epoch'] and plan['checkpoints']==[plan['steps']],'terminal plan')
    target,key=supervision(rt,t,mode);batches=[];stream=[]
    for epoch in range(4):
        b=core.batches(t['lens'],k,seed,epoch);check(len(b)==plan['per_epoch'] and digest(b)==plan['epoch_digests'][epoch],'batch order')
        stream.extend(core.tensorhash(target[index]) for index in b);batches.append(b)
    binding=arm_key(t,name,run,targets,rt.initial)
    return plan,batches,stream,binding

def initialize(rt,seed):
    model,opt=rt.core.construct(seed,arch=rt.arch);check(not opt.state and rt.core.weights(model.state_dict())==rt.initial[str(seed)],'start identity');return model,opt

def train(rt,folder,t,name,run,targets,reference):
    k,seed,mode=split(name);st=rt.st;core=rt.core;torch=rt.torch
    check(not folder.exists(),'no arm replay');g.create(folder);clock=folder/'clock'
    # Only use existing metadata before the first clock. All stream construction is charged.
    binding=arm_key(t,name,run,targets,rt.initial)
    with st.reserve(clock,binding):
        plan,epochs,expected,b=layout(rt,t,name,run,targets);check(b==binding,'plan changed');model,opt=initialize(rt,seed);model.train();history=[];stats=[];stream=[];rng_pairs=[]
        check(reference is None or len(reference)==plan['steps'],'reference size')
    for part in (0,1):
        with st.reserve(clock,binding) as deadline:
            tic=time.monotonic();cpu=time.process_time()
            for e in (2*part,2*part+1):
                core.epoch_seed(k,seed,e);seed_state=torch.Generator().manual_seed(10000000+seed*100000+k*100+e).get_state()
                check(torch.equal(torch.get_rng_state(),seed_state),'dropout seed')
                for ix in epochs[e]:
                    check(time.monotonic()+3<deadline,'segment time');j=len(history);x=[t['x'][i] for i in ix];y=[t['y'][i] for i in ix];pre=core.tensorhash(torch.get_rng_state())
                    if mode=='uniform':r,z=core.step(model,opt,x,y,j,plan['steps']);v=core.tensorhash(torch.tensor(y,dtype=torch.long))
                    else:r,z,v=rt.tr.step(model,opt,x,y,t['targets'][mode][ix],j,plan['steps'])
                    post=core.tensorhash(torch.get_rng_state());check(pre!=post and v==expected[j] and z[2]==c.rate(j,plan['steps']),'step signal')
                    check(reference is None or reference[j]==r,'unmatched triplet stream');history.append(r);stats.append(z);stream.append(v);rng_pairs.append((pre,post))
            n=len(history);check(n==2*(part+1)*plan['per_epoch'],'segment boundary')
            if not part:
                save(folder/'midpoint.json',dict(step=n,binding=binding,model=core.weights(model.state_dict()),trace=digest(history),target=digest(stream),rng=core.tensorhash(torch.get_rng_state()),stats=digest(stats)))
            else:
                # Store post-RNG hashes; reconstruct each initial pre-RNG hash from the actual epoch seed.
                save(folder/'rng.json',[q[1] for q in rng_pairs]);st.write(folder,binding,None,model,opt,history,stats,plan,tic,cpu)
    used,ledger=g.clocks(clock,binding);step=folder/f"step-{plan['steps']:04d}"
    row=dict(arm=name,binding=binding,initial=rt.initial[str(seed)],steps=len(history),model=core.weights(model.state_dict()),trace=digest(history),target=digest(stream),
             midpoint=filehash(folder/'midpoint.json'),post_rng=filehash(folder/'rng.json'),terminal=filehash(step/'record.json'),ledger=ledger,charged_s=used)
    save(folder/'done.json',row)

def replay_trace(rt,t,k,seed,epochs,posts,history):
    # Independently rebuild step evidence without running the model or drawing dropout again.
    torch=rt.torch;core=rt.core;n=len(history);check(len(posts)==n and all(g.valid(v) for v in posts),'RNG evidence');j=0
    for e,b in enumerate(epochs):
        pre=core.tensorhash(torch.Generator().manual_seed(10000000+seed*100000+k*100+e).get_state())
        for ix in b:
            lengths=[t['lens'][i] for i in ix];mask=torch.arange(max(lengths))[None,:]<torch.tensor(lengths)[:,None];gold=torch.tensor([t['y'][i] for i in ix],dtype=torch.long)
            check(posts[j]!=pre and digest([pre,posts[j],j,c.rate(j,n),core.tensorhash(gold),core.tensorhash(mask)])==history[j],'reconstructed stream')
            pre=posts[j];j+=1
    check(j==n,'trace count')

def inspect(rt,folder,t,name,run,targets):
    k,seed,mode=split(name);plan,epochs,stream,b=layout(rt,t,name,run,targets);n=plan['steps'];half=n//2;step=folder/f'step-{n:04d}'
    exact(folder,{'clock','midpoint.json','rng.json','done.json',step.name});exact(step,{'record.json','state.pt'});clock=folder/'clock';used,ledger=g.clocks(clock,b)
    mid=read(folder/'midpoint.json');posts=read(folder/'rng.json');done=read(folder/'done.json');term=read(step/'record.json');g.regular(step/'state.pt')
    check(term['step']==n and term['binding']==b and term['previous'] is None and term['bytes']==(step/'state.pt').stat().st_size<=c.STATE and term['payload']==filehash(step/'state.pt'),'terminal identity')
    check(term['rng']==posts[-1] and mid['rng']==posts[half-1] and mid['binding']==b and mid['step']==half and g.valid(mid['model']),'midpoint identity')
    check(done==dict(arm=name,binding=b,initial=rt.initial[str(seed)],steps=n,model=term['model'],trace=term['trace'],target=digest(stream),midpoint=filehash(folder/'midpoint.json'),post_rng=filehash(folder/'rng.json'),terminal=filehash(step/'record.json'),ledger=ledger,charged_s=used),'completion record')
    rows,_=rt.st.records(folder,b,plan);check(rows==[term],'terminal inventory');model,opt=initialize(rt,seed);history,stats=rt.st.restore(folder,b,model,opt,plan,rows)
    check(rt.core.weights(model.state_dict())==term['model'] and len(history)==len(stats)==n,'restored identity')
    check(mid['trace']==digest(history[:half]) and mid['stats']==digest(stats[:half]) and mid['target']==digest(stream[:half]),'midpoint trace')
    replay_trace(rt,t,k,seed,epochs,posts,history)
    return dict(midpoint=mid,terminal=term,done=done,done_hash=filehash(folder/'done.json')),history

def compare_stream(records,refs,name,hist):
    k,s,m=split(name);check(hist==refs.setdefault((k,s),hist),'triplet trace');cohort=[v for n,v in records.items() if split(n)[:2]==(k,s)]
    check(len({x['done']['target'] for x in cohort})==len(cohort),'identical supervision')
    for key in ('midpoint','terminal'):check(len({(x[key]['trace'],x[key]['rng']) for x in cohort})==1,'triplet RNG or trace')

def queue(rt,root,ctx,run,targets,limit,guard):
    folder=root/'arms';planned=names();done=g.prefix(folder);records={};refs={}
    check(type(limit) is int and 0<=limit<=len(planned),'arm count')
    # No capacity credit from the mere presence of a state. Check the entire ordered prefix first.
    for name in done:
        k,_,_=split(name);v,h=inspect(rt,folder/name,ctx[k],name,run,targets);records[name]=v;compare_stream(records,refs,name,h)
    g.witnesses(root,records,False);guard(len(records))
    if limit:check(len(done)<len(planned),'already complete')
    for name in planned[len(done):len(done)+limit]:
        k,s,_=split(name);guard(len(records));train(rt,folder/name,ctx[k],name,run,targets,refs.get((k,s)))
        v,h=inspect(rt,folder/name,ctx[k],name,run,targets);records[name]=v;compare_stream(records,refs,name,h);guard(len(records))
        print('Verified terminal',name,'updates',len(h),'charged',round(v['done']['charged_s'],4),flush=True)
    check(len(set(z['done']['model'] for z in records.values()))==len(records),'repeated student state');return records

def seal(root,records,run,targets,create):
    check(list(records)==names() and len({v['done']['model'] for v in records.values()})==30,'joint panel');w=g.witnesses(root,records,True)
    ex=dict(run=run,targets=targets,arms=records,witnesses=w);freeze=dict(run=run,targets=targets,execution=g.hx(g.encode(ex)),models={k:r['terminal']['model'] for k,r in records.items()},original_test_opened=False,original_dev_opened=False)
    if create:
        check(not (root/'scores').exists() and not (root/'freeze.json').exists() and not (root/'execution.json').exists(),'one freeze');save(root/'execution.json',ex);save(root/'freeze.json',freeze)
    check(read(root/'execution.json',freeze['execution'])==ex and read(root/'freeze.json')==freeze,'frozen identity');return freeze

"""SST development only: movie-text replacement detection before matched KD."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

from .data import sha256
from .kd_cache import digest, teacher_tokens
from .model import load_bundle
from .repr_aux import choose_snippets
from .repr_data import Targets,bind,inputs,shards
from .repr_model import KIND,WordPieceTransformer,read_tokenizer
from .repr_train import evaluate,optimizer,rec_rank,save,step
from .research_ordinal import checkpoint
from .scratch_data import key
from .scratch_plus import batches,hashes,tensor_batch
from .util import cpu,get_json,put_json,seed_all


def candidate_table(seqs,tok,cfg,size):
    count=np.bincount(np.concatenate([np.asarray(row,dtype=np.int32) for row in seqs]),minlength=size)
    alt={}; buckets={}; by_id={i:t for t,i in tok.get_vocab().items()}; special=set(tok.all_special_ids)
    for i,n in enumerate(count):
        if i not in special and n>=2:
            b=(int(n).bit_length(),by_id.get(i,'').startswith('##'))
            alt[i]=b; buckets.setdefault(b,[]).append(i)
    rng=np.random.default_rng(cfg['seed']); table=np.tile(np.arange(size,dtype=np.int64)[:,None],(1,cfg['replacement_candidates']))
    for i,b in alt.items():
        options=buckets[b]
        if len(options)<2:
            options=buckets.get((max(1,b[0]-1),b[1]),options)
        table[i]=rng.choice(options,size=cfg['replacement_candidates'],replace=True)
    return torch.from_numpy(table)


def corrupt(ids,mask,table,rate,g):
    col=torch.randint(table.shape[1],ids.shape,generator=g)
    replacement=table[ids,col]
    positives=mask & (replacement!=ids) & (torch.rand(ids.shape,generator=g)<rate)
    return torch.where(positives,replacement,ids),positives


def pretext_objective(m,h,ids,mask,table,cfg,g):
    w,y=corrupt(ids,mask,table,cfg['replacement_rate'],g); _,_,last=m(w,mask,features=True)
    score=h(last).squeeze(-1); vec=F.binary_cross_entropy_with_logits(score,y.float(),reduction='none')
    p=mask&y; n=mask&~y
    loss=.5*(vec[p].mean() if p.any() else score.sum()*0)+.5*(vec[n].mean() if n.any() else score.sum()*0)
    return loss,int((score[p]>0).sum()),int(p.sum()),int((score[n]<0).sum()),int(n.sum())


def model_init(cfg,arch):
    seed_all(cfg['seed']); return WordPieceTransformer(**arch)


def pretrain(a,cfg,arch,tok,train,sd,tr_key):
    d=a.out/'pretext';d.mkdir(exist_ok=True);target=d/'model.safetensors';done=d/'done.json'
    if done.exists():
        r=get_json(done); assert r['input_key']==tr_key and r['model_sha256']==sha256(target); return r
    m=model_init(cfg,arch); h=nn.Linear(arch['width'],1); opt=torch.optim.AdamW([*m.parameters(),*h.parameters()],lr=cfg['pretext_lr'],weight_decay=.02)
    table=candidate_table(train,tok,cfg,arch['vocab_size']); bs=cfg['pretext_batch']; tr=[(s,0) for s in train]; va=[(s,0) for s in sd]
    p=d/'local-resume.pt';ep0=1;j0=0;hist=[];spent=0.;g=torch.Generator().manual_seed(cfg['seed']+17)
    if p.exists():
        r=torch.load(p,map_location='cpu',weights_only=True);m.load_state_dict(r['m']);h.load_state_dict(r['h']);opt.load_state_dict(r['optimizer']);torch.random.set_rng_state(r['rng']);g.set_state(r['g']);ep0=r['epoch'];j0=r['position'];hist=r['hist'];spent=r['wall_seconds'];print('pretext resume',ep0,j0,flush=True)
    start=time.monotonic(); last=start
    def persist(e,j):checkpoint(p,dict(m=m.state_dict(),h=h.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),g=g.get_state(),epoch=e,position=j,hist=hist,wall_seconds=spent+time.monotonic()-start))
    for ep in range(ep0,cfg['pretext_epochs']+1):
        m.train();h.train();steps=batches(tr,bs,cfg['seed']+ep)
        for j,ix in enumerate(steps):
            if ep==ep0 and j<j0:continue
            ids,mask,_=tensor_batch(tr,ix);opt.zero_grad(set_to_none=True);loss,*_=pretext_objective(m,h,ids,mask,table,cfg,g);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if (j+1)%cfg['checkpoint_every']==0:persist(ep,j+1)
            if time.monotonic()-last>=50:print('pretext',ep,j+1,'/',len(steps),flush=True);last=time.monotonic()
        m.eval();h.eval(); g_eval=torch.Generator().manual_seed(cfg['seed']+81); accum=np.zeros(4,dtype=np.int64)
        with torch.inference_mode():
            for ix in batches(va,bs):
                ids,mask,_=tensor_batch(va,ix);_,*r=pretext_objective(m,h,ids,mask,table,cfg,g_eval);accum+=r
        p_hit,p_n,n_hit,n_n=map(int,accum);r=dict(epoch=ep,replacement_recall=p_hit/p_n,untouched_recall=n_hit/n_n,balanced_accuracy=.5*(p_hit/p_n+n_hit/n_n),modified=p_n,unchanged=n_n);hist.append(r);persist(ep+1,0);print('pretext internal',r,flush=True)
    tmp=d/'model.part';save_file(m.state_dict(),str(tmp));tmp.replace(target)
    r=dict(input_key=tr_key,history=hist,model_sha256=sha256(target),wall_seconds=spent+time.monotonic()-start);put_json(done,r);return r


def downstream(a,arm,cfg,pri,arch,tokenizer_dir,prep,x,ix,roots,ri,targets,internal,dev):
    d=a.out/arm;d.mkdir(exist_ok=True);done=d/'done.json'
    if done.exists():
        r=get_json(done);assert hashes(d/'bundle')==r['bundle_sha256'];return r
    model=model_init(cfg,arch)
    if arm=='unlabeled-pretext':
        p=a.out/'pretext'/'model.safetensors'
        if sha256(p)!=prep['model_sha256']:raise ValueError('Pretext checkpoint changed')
        base_state={k:v.clone() for k,v in model.classifier.state_dict().items()};model.load_state_dict(load_file(str(p)))
        if any(not torch.equal(v,model.classifier.state_dict()[k]) for k,v in base_state.items()):raise ValueError('Pretext updated downstream classifier unexpectedly')
    seed_all(cfg['seed']+11); dummy=nn.Identity(); state_path=d/'local-resume.pt';state=None;phase0=0;e0=1;j0=0;hist=[];spent=0.;best=None
    if state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=True);model.load_state_dict(state['m']);torch.random.set_rng_state(state['rng']);phase0=state['phase'];e0=state['epoch'];j0=state['position'];hist=state['hist'];spent=state['seconds'];best=state['best'];print(arm,'resume',phase0,e0,j0,flush=True)
    start=time.monotonic();last=start; phases=[('expanded',x,ix,cfg['expanded_epochs'],pri['learning_rate']),('root',roots,ri,cfg['root_epochs'],pri['root_learning_rate'])]
    for phase in range(phase0,len(phases)):
        name,data,indices,epochs,lr=phases[phase]; opt=optimizer(model,dummy,'logit',lr,pri)
        if phase==phase0 and state is not None and state['optimizer'] is not None:opt.load_state_dict(state['optimizer'])
        def persist(ph,e,j,o):checkpoint(state_path,dict(m=model.state_dict(),rng=torch.random.get_rng_state(),optimizer=o,phase=ph,epoch=e,position=j,hist=hist,best=best,seconds=spent+time.monotonic()-start))
        for ep in range(e0 if phase==phase0 else 1,epochs+1):
            order=batches(data,pri['batch'],cfg['seed']+ep+phase*100); model.train(); t=time.monotonic()
            for j,bi in enumerate(order):
                if phase==phase0 and ep==e0 and j<j0:continue
                pos=((ep-1)*len(order)+j+1)/(epochs*len(order)); mult=(pos/.08) if pos<.08 else .22+.78*(1+math.cos(math.pi*(pos-.08)/.92))/2
                opt.param_groups[0]['lr']=lr*mult;step(model,dummy,opt,data,indices,bi,targets,None,'logit',0,pri)
                if (j+1)%cfg['checkpoint_every']==0:persist(phase,ep,j+1,opt.state_dict())
                if time.monotonic()-last>=50:print(arm,name,ep,j+1,'/',len(order),flush=True);last=time.monotonic()
            r=dict(phase=name,epoch=ep,internal=evaluate(model,internal,pri['batch']),updates=len(order),seconds=time.monotonic()-t);hist.append(r)
            if best is None or rec_rank(r)>rec_rank(best):
                dest=d/f'{name}-e{ep}';save(dest,model,tokenizer_dir,dict(kind=KIND,max_len=pri['max_length'],arch=arch,research=dict(arm=arm,phase='SST dev-only',init='random',pretext=arm=='unlabeled-pretext')));best=dict(r,folder=dest.name)
            persist(phase,ep+1,0,opt.state_dict()); print(arm,name,ep,r['internal']['accuracy'],flush=True)
        persist(phase+1,1,0,None)
    selected,_,_=load_bundle(d/best['folder']);dv=evaluate(selected,dev,pri['batch'])
    r=dict(arm=arm,history=hist,best=best,dev=dv,bundle_sha256=hashes(d/best['folder']),charged_checkpoint_seconds=spent+time.monotonic()-start,parameters=sum(p.numel() for p in selected.parameters()))
    put_json(done,r);print(arm,'SST DEV',dv['accuracy'],flush=True);return r


def run(a):
    cpu(1);cfg=get_json(a.config);pri=get_json(a.prior_config);ac=get_json(a.prior_aux);a.out.mkdir(parents=True,exist_ok=True)
    if list(a.sst_data.rglob('*.test')):raise ValueError('No SST test files allowed')
    t0=time.monotonic(); lock=dict(source=sha256(Path(__file__)),protocol=sha256(a.config),prior=sha256(a.prior_config),train_cache_manifest=sha256(a.prior_run/'training-features'/'manifest.json'))
    p=a.out/'lock.json'
    if p.exists() and lock!=get_json(p):raise ValueError('Pretext lock mismatch')
    put_json(p,lock);arch=dict(pri['arch'],width=cfg['width'],layers=cfg['layers']);tok=read_tokenizer(a.teacher)
    ex,root,iv,dv,rows,_=inputs(a.sst_data,pri); fit_text_keys={key(r.text) for r in rows+iv+dv}; ac=dict(ac,max_snippets=cfg['pretext_rows']+cfg['pretext_dev_rows'])
    old=a.prior_run/'training-features'; feat=get_json(a.prior_run/'features.json');
    if lock['train_cache_manifest']!=feat['manifest_sha256']:raise ValueError('Wrong teacher cache')
    def encode(rows):return teacher_tokens(tok,rows,pri['max_length'])
    local=a.out/'local-pretext-sequences.npz'; data_record=a.out/'pretext-inputs.json'
    if data_record.exists():
        info=get_json(data_record)
        if sha256(local)!=info['archive_sha256']:raise ValueError('Pretext sequence cache changed')
        with np.load(local,allow_pickle=False) as z:
            packed=z['ids']; offsets=z['offsets']; seq=[packed[offsets[i]:offsets[i+1]].tolist() for i in range(len(offsets)-1)]
    else:
        texts=choose_snippets(a.imdb_unsupervised,fit_text_keys,ac); seq=encode(texts)
        cp=local.with_suffix('.part.npz');np.savez_compressed(cp,ids=np.concatenate(seq).astype(np.int32),offsets=np.r_[0,np.cumsum([len(s) for s in seq])]);cp.replace(local)
        info=dict(rows=len(seq),archive_sha256=sha256(local),rows_sha256=digest([r.id for r in texts]),excludes_sst_train_internal_dev_exact=True);put_json(data_record,info)
    n=len(seq)-cfg['pretext_dev_rows']
    if n < .95*cfg['pretext_rows']:raise ValueError('Insufficient pretext train rows')
    print('RTD rows',n,'pretext internal',len(seq)-n,flush=True)
    prep=pretrain(a,cfg,arch,tok,seq[:n],seq[n:],info['archive_sha256']); del seq
    seq=encode(rows);ts=Targets(shards(old,bind(rows,seq,feat['tokenization'],pri),seq,pri),pri['shard_rows'],pri['feature_width']);mid={r.id:i for i,r in enumerate(rows)}
    labels=lambda q:list(zip([seq[mid[r.id]] for r in q],[r.label for r in q]));ev=lambda q:list(zip(encode(q),[r.label for r in q]))
    i_data=ev(iv);d_data=ev(dv);print('SST fit rows',len(ex),'root',len(root),'dev',len(dv),flush=True)
    runs=[downstream(a,k,cfg,pri,arch,a.teacher,prep,labels(ex),[mid[r.id] for r in ex],labels(root),[mid[r.id] for r in root],ts,i_data,d_data) for k in cfg['arms']]
    put_json(a.out/'report.json',dict(lock=lock,pretext_input=info,pretext=prep,runs=runs,elapsed_this_invocation_seconds=time.monotonic()-t0,original_sst_test_opened=False,imdb_or_yelp_test_opened=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('sst-data','imdb-unsupervised','prior-run','teacher','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-pretext-v1.json'));p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'));p.add_argument('--prior-aux',type=Path,default=Path('configs/repr-auxiliary.json'));run(p.parse_args())


if __name__=='__main__':main()

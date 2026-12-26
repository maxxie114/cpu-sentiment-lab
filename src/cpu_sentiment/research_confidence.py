"""SST dev-only: matched random/high-confidence sampling of the same cached movie-sentence pool."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file
import torch

from .data import sha256
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_aux import choose_snippets
from .repr_data import Targets,binary_read,bind,inputs,shards
from .repr_model import FeatureHead
from .repr_train import evaluate,optimizer,save,step
from .research_ordinal import checkpoint
from .scratch_data import key
from .scratch_plus import batches,hashes
from .util import cpu,get_json,put_json,seed_all


def selections(rows,seq,margins,c):
    groups=defaultdict(list)
    if not np.isfinite(margins).all() or len(rows)!=len(margins) or len(seq)!=len(rows):raise ValueError('Wrong score or token alignment')
    for i,m in enumerate(margins):groups[(int(m>0),sum(len(seq[i])>b for b in c['length_bins']))].append(i)
    ss=[[],[]]; report=[]
    for (label,b),ids in sorted(groups.items()):
        n=math.floor(c['sample_fraction']*len(ids)); tie=lambda i:digest([c['seed'],rows[i].id])
        low=sorted(ids,key=tie)[:n]; high=sorted(ids,key=lambda i:(-abs(margins[i]),tie(i)))[:n]
        ss[0].extend(low);ss[1].extend(high)
        report.append(dict(teacher_polarity=label,length_bin=b,pool=len(ids),per_arm=n,random_mean_abs_margin=float(np.mean(np.abs(margins[low]))) if n else None,
                           high_mean_abs_margin=float(np.mean(np.abs(margins[high]))) if n else None))
    return [sorted(q) for q in ss],report


def arm(a,name,base,fh,root,ri,aux,ai,rt,at,types,internal,dev,pri,c):
    d=a.out/name; d.mkdir(exist_ok=True); done=d/'done.json'
    if done.exists():
        r=get_json(done)
        if hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Completed confidence checkpoint changed')
        return r
    seed_all(c['seed']);m,_,meta=load_bundle(base);h=FeatureHead(pri['arch']['width'],pri['feature_width']);h.load_state_dict(load_file(str(fh)))
    setups=[('transfer',aux,ai,at,c['transfer_epochs'],c['transfer_feature_weight']),('feature',root,ri,rt,c['root_epochs'],c['root_feature_weight'])]
    p=d/'local-resume.pt'; phase0=0;e0=1;j0=0;spent=0.;hist=[];state=None
    if p.exists():
        state=torch.load(p,map_location='cpu',weights_only=True);m.load_state_dict(state['model']);h.load_state_dict(state['head']);torch.random.set_rng_state(state['rng']);phase0=state['phase'];e0=state['epoch'];j0=state['position'];spent=state['wall_seconds'];hist=state['history']
        print(name,'resume phase',phase0,'epoch',e0,'batch',j0,flush=True)
    start=time.monotonic()
    for phase in range(phase0,len(setups)):
        mode,data,ids,targets,epochs,fw=setups[phase]; opt=optimizer(m,h,mode,pri['root_learning_rate'],pri)
        if state is not None and phase==phase0 and state['opt'] is not None:opt.load_state_dict(state['opt'])
        def persist(k,ep,j,os):
            checkpoint(p,dict(model=m.state_dict(),head=h.state_dict(),opt=os,rng=torch.random.get_rng_state(),phase=k,epoch=ep,position=j,wall_seconds=spent+time.monotonic()-start,history=hist))
        first=e0 if phase==phase0 else 1
        for e in range(first,epochs+1):
            es=time.monotonic();m.train();h.train();order=batches(data,pri['batch'],c['seed']+e+1000*phase)
            for j,ix in enumerate(order):
                if phase==phase0 and e==e0 and j<j0:continue
                step(m,h,opt,data,ids,ix,targets,types,mode,fw,pri)
                if (j+1)%c['checkpoint_every_batches']==0:persist(phase,e,j+1,opt.state_dict())
            r=dict(phase=mode,epoch=e,internal=evaluate(m,internal,pri['batch']),seconds=time.monotonic()-es,updates=len(order));hist.append(r)
            persist(phase,e+1,0,opt.state_dict());put_json(d/'history.json',hist);print(name,mode,e,r['internal']['accuracy'],round(r['seconds'],2),flush=True)
        persist(phase+1,1,0,None)
    dev_metrics=evaluate(m,dev,pri['batch']); save(d/'bundle',m,base,dict(meta,research=dict(arm=name,phase='SST dev-only confidence data selection',init='continued previous random-init student')))
    r=dict(arm=name,dev=dev_metrics,history=hist,charged_checkpoint_seconds=spent+time.monotonic()-start,bundle_sha256=hashes(d/'bundle'))
    put_json(done,r);print(name,'SST DEV',dev_metrics['accuracy'],flush=True);return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('sst-data','imdb-unsupervised','prior-run','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'));p.add_argument('--prior-aux',type=Path,default=Path('configs/repr-auxiliary.json'))
    a=p.parse_args();cpu(1);c=get_json(a.config);pri=get_json(a.prior_config);ac=get_json(a.prior_aux)
    a.out.mkdir(parents=True,exist_ok=True)
    if list(a.sst_data.rglob('*.test')):raise ValueError('SST test must remain out of this experiment directory')
    prior=a.prior_run; br=prior/'refinement-freeze.json'
    if sha256(br)!=c['base_freeze_sha256']:raise ValueError('Wrong previous freeze')
    f=get_json(br)['primary']['feature']; b=prior/f['record']['bundle']
    if hashes(b)!=f['bundle_sha256']:raise ValueError('Wrong original feature starting checkpoint')
    lock=dict(source=sha256(Path(__file__)),protocol=sha256(a.config),prior=sha256(a.prior_config),prior_aux=sha256(a.prior_aux),base=sha256(br),
              started_at_utc=datetime.now(timezone.utc).isoformat())
    p=a.out/'lock.json'
    if p.exists():
        old=get_json(p)
        if any(old.get(k)!=v for k,v in lock.items() if k!='started_at_utc'):raise ValueError('Confidence lock changed')
        lock=old
    else:put_json(p,lock)
    start=time.monotonic();_,roots,valid,dev,expanded,_=inputs(a.sst_data,pri);exclusions={key(r.text) for r in expanded+valid+dev}
    rows=choose_snippets(a.imdb_unsupervised,exclusions,ac); rm,tok,_=load_bundle(b); del rm
    def enc(rows):return teacher_tokens(tok,rows,pri['max_length'])
    auxseq=enc(rows); rootseq=enc(expanded)
    af=get_json(prior/'aux-features.json'); rf=get_json(prior/'features.json'); am=prior/'aux-features'; rm=prior/'training-features'
    if sha256(am/'manifest.json')!=af['manifest_sha256'] or sha256(rm/'manifest.json')!=rf['manifest_sha256']:raise ValueError('Historical cached features changed')
    spec=rf['tokenization']; aux=shards(am,bind(rows,auxseq,spec,pri),auxseq,pri); root=shards(rm,bind(expanded,rootseq,spec,pri),rootseq,pri)
    at=Targets(aux,pri['shard_rows'],pri['feature_width']);rt=Targets(root,pri['shard_rows'],pri['feature_width']); ls=np.concatenate([np.asarray(z[2]) for z in aux]); margins=ls[:,1]-ls[:,0]
    selected,audit=selections(rows,auxseq,margins,c)
    put_json(a.out/'audit.json',dict(pool=len(rows),each_arm=len(selected[0]),strata=audit,intersection=len(set(selected[0])&set(selected[1])),original_test_opened=False))
    print('confirmed cached movie pool and exact matched strata',len(rows),len(selected[0]),'seconds',round(time.monotonic()-start,2),flush=True)
    vocab=pri['arch']['vocab_size']; types=torch.from_numpy(binary_read(prior/'type-features.npy',rf['type_sha256'],(vocab,pri['arch']['width']),np.float16).copy())
    h=prior/'runs'/f['record']['name']/(f['record']['phase']+'-feature-head.safetensors'); rid={r.id:i for i,r in enumerate(expanded)}; ri=[rid[r.id] for r in roots]
    train_root=[(rootseq[i],r.label) for r,i in zip(roots,ri)];iv=list(zip(enc(valid),[r.label for r in valid]));dv=list(zip(enc(dev),[r.label for r in dev]));base_model,_,_=load_bundle(b); baseline=evaluate(base_model,dv,pri['batch']);del base_model
    results=[arm(a,name,b,h,train_root,ri,[(auxseq[i],0) for i in ix],ix,rt,at,types,iv,dv,pri,c) for name,ix in zip(c['arms'],selected)]
    put_json(a.out/'report.json',dict(lock=lock,audit=get_json(a.out/'audit.json'),baseline=baseline,runs=results,elapsed_this_invocation_seconds=time.monotonic()-start,original_test_opened=False))


if __name__=='__main__':main()

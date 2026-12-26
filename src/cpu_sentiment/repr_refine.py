"""Exploratory train-only anisotropy diagnostic and budget-gated matched refinement."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .data import sha256
from .kd_cache import digest, teacher_tokens
from .model import load_bundle
from .repr_amend import validate_core
from .repr_data import Targets, binary_read, bind, inputs, shards
from .repr_deploy import validate_amendment
from .repr_model import FeatureHead, read_tokenizer
from .repr_train import evaluate, fit_phase, rec_rank, utc
from .scratch_plus import batches, hashes, tensor_batch
from .util import cpu, get_json, put_json, rss_mb


def weighted(tok,cls):
    return .65*tok+.35*cls


def evidence(baseline,trained):
    fraction=(1-baseline)/max(1e-8,1-trained)
    return baseline<=.20 or (baseline<=.40 and (abs(baseline-trained)<=.05 or fraction>=.80)),fraction


class CenteredHead(FeatureHead):
    def __init__(self,width,rank,mean,std):
        super().__init__(width,rank)
        self.register_buffer('mean',mean)
        self.register_buffer('std',std.clamp_min(.10))

    def forward(self,middle,last,target,mask):
        prediction=torch.stack((self.intermediate(middle),self.last(last)),dim=2)
        s=F.normalize((prediction-self.mean)/self.std,dim=-1)
        t=F.normalize((target.detach()-self.mean)/self.std,dim=-1)
        cost=((s-t).square().sum(-1)*.5).mean(-1)
        return weighted(cost.masked_fill(~mask,0).sum()/mask.sum().clamp_min(1),
                        (cost[:,0]*mask[:,0]).sum()/mask[:,0].sum().clamp_min(1))


def data_setup(a,cfg,feat):
    tok=read_tokenizer(a.teacher)
    ex,roots,val,dev,rows,_=inputs(a.data,cfg)
    token=teacher_tokens(tok,rows,cfg['max_length'])
    folder=a.out/'training-features'
    if sha256(folder/'manifest.json')!=feat['manifest_sha256']:
        raise ValueError('Core teacher cache changed')
    ts=Targets(shards(folder,bind(rows,token,feat['tokenization'],cfg),token,cfg),cfg['shard_rows'],cfg['feature_width'])
    return tok,ex,val,dev,token,ts


@torch.inference_mode()
def diagnostic(model,head,targets,data,nb,indices_fit,indices_check,width):
    sum_=torch.zeros((2,width),dtype=torch.float64); squared=sum_.clone(); count=0
    for ix in (indices_fit[i:i+nb] for i in range(0,len(indices_fit),nb)):
        ids,mask,_=tensor_batch(data,ix)
        _,z=targets.pick(ix,ids.shape[1],True)
        v=z[mask].double(); sum_+=v.sum(0); squared+=v.square().sum(0); count+=len(v)
    mean=(sum_/count).float(); std=(squared/count-(sum_/count).square()).clamp_min(0).sqrt().float()
    total=torch.zeros((2,2,2),dtype=torch.float64); nt=nr=0
    for ix in (indices_check[i:i+nb] for i in range(0,len(indices_check),nb)):
        ids,mask,_=tensor_batch(data,ix)
        _,z=targets.pick(ix,ids.shape[1],True)
        _,m,l=model(ids,mask,features=True)
        pred=torch.stack((head.intermediate(m),head.last(l)),dim=2)
        for i,p in enumerate((mean.expand_as(z),pred)):
            loss=1-F.cosine_similarity(p,z,dim=-1,eps=1e-6)
            total[i,0]+=loss[mask].double().sum(0)
            total[i,1]+=loss[:,0].double().sum(0)
        nt+=int(mask.sum()); nr+=len(ix)
    both=weighted(total[:,0]/nt,total[:,1]/nr)
    constant,trained=both.mean(1).tolist(); supports,fraction=evidence(constant,trained)
    return mean,std,dict(calibration_rows=len(indices_fit),comparison_rows=nr,comparison_tokens=nt,
           constant_weighted_cosine_loss=constant,trained_head_weighted_cosine_loss=trained,
           constant_per_layer=both[0].tolist(),trained_per_layer=both[1].tolist(),
           constant_gain_fraction_over_zero_cosine=fraction,supports_refinement=supports,
           mean_vector_norms=mean.norm(dim=1).tolist(),channels_below_std_floor=(std<.10).sum(1).tolist())


def acquire_head(a,f,cfg,center=None):
    cls=FeatureHead if center is None else CenteredHead
    args=(cfg['arch']['width'],cfg['feature_width'])+(() if center is None else center)
    head=cls(*args)
    state=load_file(str(a.out/'runs'/f['name']/(f['phase']+'-feature-head.safetensors')),device='cpu')
    status=head.load_state_dict(state,strict=center is None)
    if center is not None and (set(status.missing_keys)!={'mean','std'} or status.unexpected_keys):raise ValueError('Feature head changed')
    return head


def run(a,cfg):
    start=time.monotonic()
    if any((a.out/n).exists() for n in ('refinement-decision.json','deployment-freeze.json','secondary-opened.json')) or list(a.data.rglob('*.test')):
        raise ValueError('Diagnostic/refinement already begun or test/deployment sealed')
    core=validate_core(a); amended=validate_amendment(a)
    protocol=get_json(a.out/'refinement-protocol.json'); code=get_json(a.out/'refinement-code-lock.json')
    if (code['source_sha256']!=sha256(Path(__file__)) or code['protocol_sha256']!=sha256(a.out/'refinement-protocol.json')
        or protocol['core_freeze_sha256']!=sha256(a.out/'freeze.json')):raise ValueError('Refinement protocol changed')
    feat=get_json(a.out/'features.json'); study=get_json(a.out/'study-lock.json')
    spent=core['elapsed_seconds']+feat['elapsed_seconds']+amended['amendment_elapsed_seconds']
    remain=cfg['budget_seconds']-spent
    projected=150+1.5*float(study['probe']['feature']['estimated_expanded_seconds'])*(protocol['refinement_rows']/feat['expanded_rows'])*2*protocol['epochs_per_arm']
    d=dict(started_at_utc=utc(),remaining_seconds=remain,projected_refinement_seconds=projected,reserve_seconds=120,eligible=False)
    attempts=[]; devs={}
    if remain>=protocol['min_remaining_seconds']:
        tok,ex,val,dev,seq,ts=data_setup(a,cfg,feat)
        data=[(seq[i],r.label) for i,r in enumerate(ex)]
        ranked=sorted(range(len(ex)),key=lambda i:digest(['repr-refine-diagnostic',ex[i].id]))
        n=protocol['diag_calibration_rows']; m=n+protocol['diag_comparable_rows']
        f=core['primary']['feature']['record']; model,_,_=load_bundle(a.out/f['bundle']); model.eval()
        center1,center2,diag=diagnostic(model,acquire_head(a,f,cfg),ts,data,cfg['batch'],ranked[:n],ranked[n:m],cfg['feature_width'])
        d['diagnostic']=diag; d['post_diagnostic_remaining_seconds']=remain-(time.monotonic()-start)
        d['eligible']=bool(diag['supports_refinement'] and d['post_diagnostic_remaining_seconds']>=max(protocol['min_remaining_seconds'],projected+120))
        print('refinement diagnostic:',json.dumps(d),flush=True)
        if d['eligible']:
            chosen=sorted(ranked[:protocol['refinement_rows']]); deadline=start+remain-120
            type_targets=binary_read(a.out/'type-features.npy',feat['type_sha256'],(cfg['arch']['vocab_size'],cfg['arch']['width']),np.float16)
            types=torch.from_numpy(type_targets.copy())
            vd=list(zip(teacher_tokens(tok,val,cfg['max_length']),[r.label for r in val]))
            # Both arms continue at the same lower root-stage LR, on identical expanded samples.
            for name,center in [('cosine-refine-s17',None),('centered-refine-s17',(center1,center2))]:
                rec=dict(name=name,arm=name.rsplit('-s',1)[0],seed=f['seed'],status='running',parameters=f['parameters'],continued_from=f['bundle'])
                attempts.append(rec); history=[]; t0=time.monotonic(); put_json(a.out/'refinement-attempts.json',attempts)
                try:
                    mod,_,_=load_bundle(a.out/f['bundle']); h=acquire_head(a,f,cfg,center)
                    result=fit_phase(mod,h,'feature',name,'refinement',protocol['epochs_per_arm'],[data[i] for i in chosen],chosen,ts,types,vd,a,cfg,f['seed'],deadline,history,aux_weight=.35,lineage=f['bundle'])
                    rec.update(result,status='complete',updates=sum(r['updates'] for r in history),training_seconds=sum(r['training_seconds'] for r in history))
                except TimeoutError as exc:
                    rec.update(status='failed',error=str(exc)); d['failure']=str(exc); break
                finally:
                    rec['wall_seconds']=time.monotonic()-t0; put_json(a.out/'refinement-attempts.json',attempts)
            if len(attempts)==2 and all(r['status']=='complete' for r in attempts):
                vd2=list(zip(teacher_tokens(tok,dev,cfg['max_length']),[r.label for r in dev]))
                for r in attempts:
                    m,_,_=load_bundle(a.out/r['bundle']); assert evaluate(m,vd,cfg['batch'])==r['internal']; devs[r['name']]=evaluate(m,vd2,cfg['batch'])
                print('refinement dev:',json.dumps(devs),flush=True)
        else:
            d['skipped_because']='No strong train-only mean-matching evidence' if not diag['supports_refinement'] else 'Insufficient remaining budget'
    else:
        d['skipped_because']='Initial remaining budget below threshold'
    d.update(elapsed_seconds=time.monotonic()-start,peak_rss_mib=rss_mb())
    put_json(a.out/'refinement-attempts.json',attempts); put_json(a.out/'refinement-dev.json',devs); put_json(a.out/'refinement-decision.json',d)
    print('final refinement decision:',json.dumps(d),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--aux-config',type=Path,default=Path('configs/repr-auxiliary.json'))
    for n in ('data','teacher','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args(); cfg=get_json(a.config); cpu(cfg['threads']); run(a,cfg)


if __name__=='__main__':main()

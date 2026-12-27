"""A content-only, train-derived correction to the intermediate target direction."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import engine
import feature_diagnostic as diagnostic
from frozen_cache import check,sha256,read

HERE=Path(__file__).resolve().parent
AUDIT_SHA='f6db452c811d3fc54cc83323b6df5bd7c457005400ed3879e0915c3fa9e98665'


class ContextLayout(engine.Layout):
    @property
    def boundaries(self):
        # Preserve each expansion pass at one third and at its end, plus all root passes.
        return [n for n in super().boundaries if n>self.expanded or n%self.per_pass in (0,self.stride)]


def table(cache):
    meta=HERE/'context-audit.json';check(sha256(meta)==AUDIT_SHA,'diagnostic changed')
    info=read(meta);sums,counts=diagnostic.pooling(diagnostic.prepare(cache))
    shift=diagnostic.shrink(sums,counts)[:,0,:].copy()
    check(shift.shape==(30522,96) and counts.sum()==745920 and len(np.flatnonzero(counts))==11545,'clean type inventory')
    check(hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest()==info['counts_sha256'] and
          hashlib.sha256(shift.tobytes()).hexdigest()==info['table_sha256'],'table pin')
    return torch.from_numpy(shift)


def adjusted(ids,mask,z,delta):
    check(ids.ndim==2 and ids.shape==mask.shape and z.shape==(*ids.shape,2,delta.shape[1]),'shape')
    check(z.dtype==torch.float32 and not z.requires_grad and not delta.requires_grad and delta.dtype==z.dtype,'target type')
    check(ids.dtype==torch.long and mask.dtype==torch.bool and torch.equal(mask,ids!=0),'mask or ID')
    check(int(ids.min())>=0 and int(ids.max())<len(delta),'index')
    target=z.clone();keep=mask & (ids!=101) & (ids!=102)
    v=z[:,:,0,:];unit=F.normalize(v,p=2,dim=-1,eps=1e-12)
    # Use the unchanged input for padding, CLS, SEP and zero-length directions.
    correction=delta[ids];changed=unit-correction
    use=keep & (v.abs().sum(-1)>0) & (correction.abs().sum(-1)>0)
    target[:,:,0,:]=torch.where(use.unsqueeze(-1),changed,v)
    check(torch.isfinite(target).all(),'non-finite')
    return target


class ContextData:
    def __init__(self,data,delta):
        check(delta.ndim==2 and delta.dtype==torch.float32 and not delta.requires_grad and len(delta)>102 and
              torch.isfinite(delta).all() and torch.all(delta[[0,101,102]]==0) and
              float(torch.linalg.vector_norm(delta,dim=-1).max())<.901,'unsafe shift')
        self.data=data;self.delta=delta;self.seq=data.seq;self.gold=data.gold;self.types=data.types

    def expand(self,ix,views,arm):
        check(arm=='replay','only clean replay')
        ids,mask,y,t,z=self.data.expand(ix,views,arm)
        return ids,mask,y,t,adjusted(ids,mask,z,self.delta)


class ContextEngine(engine.Engine):
    def __init__(self,cfg,layout,seed,expected):
        check(cfg['arch']['layers']==3,'architecture')
        super().__init__(cfg,layout,seed,'replay')
        check(self.start==expected,'control initialization')
        self.base_start=self.start

    def update(self,data,batch):
        check(isinstance(data,ContextData),'missing context transform')
        return super().update(data,batch)

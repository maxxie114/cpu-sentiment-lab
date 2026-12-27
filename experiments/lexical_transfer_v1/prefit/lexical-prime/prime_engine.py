"""Lexical priming before joint training, not a model loader or an inference-time component."""
import math
import torch
import engine as e
from frozen_cache import check

START=104
UPDATES=12
RATE=.06
DIAG='52726e3baf957d58324a7055b96680f3bee30d004b21d646f3bb5be2fc29a128'

class PrimeLayout(e.Layout):
    @property
    def boundaries(self):
        return list(range(self.per_pass,self.expanded+1,self.per_pass))+[self.total]


def validate(meta,n):
    check(type(meta) is dict and set(meta)=={'rows','steps','rate','mean_cosine','before','after','target','first_id'},'priming schema')
    check(meta['rows']==n-START and meta['first_id']==START and meta['steps']==UPDATES and meta['rate']==RATE,'priming settings')
    path=meta['mean_cosine'];check(len(path)==UPDATES+1 and all(type(x) is float and math.isfinite(x) and -1.00001<=x<=1.00001 for x in path),'priming path')
    check(all(b>=a-1.e-6 for a,b in zip(path,path[1:])) and path[-1]>path[0],'priming progress')
    check(len(set(meta[k] for k in ('before','after','target')))==3 and
          all(type(meta[k]) is str and len(meta[k])==64 and not set(meta[k])-set('0123456789abcdef') for k in ('before','after','target')),'priming hashes')


@torch.no_grad()
def prime(weight,target):
    """Plain SGD on sum_i (1 - cos(w_i,t_i)); exact rowwise derivative, no assignment of t_i."""
    check(weight.device.type==target.device.type=='cpu' and weight.dtype==torch.float32 and target.dtype in (torch.float16,torch.float32) and
          weight.ndim==2 and weight.shape==target.shape and weight.shape[0]>START and not target.requires_grad,'lexical layout')
    check(weight.is_contiguous() and target.is_contiguous() and weight.untyped_storage().data_ptr()!=target.untyped_storage().data_ptr(),'alias or striding')
    w=weight[START:];t=target[START:].float();check(torch.isfinite(w).all() and torch.isfinite(t).all(),'nonfinite priming')
    check(w.norm(dim=1).min()>1e-6 and t.norm(dim=1).min()>1e-6,'priming norm')
    before=e.tensor_hash(weight);target_id=e.tensor_hash(target);v=t/t.norm(dim=1,keepdim=True);history=[]
    for j in range(UPDATES+1):
        length=w.norm(dim=1,keepdim=True);u=w/length;c=(u*v).sum(dim=1,keepdim=True)
        history.append(float(c.double().mean()))
        if j<UPDATES:w.add_((v-u*c)/length,alpha=RATE)
    result=dict(before=before,after=e.tensor_hash(weight),target=target_id,mean_cosine=history,steps=UPDATES,rate=RATE,first_id=START,rows=len(w))
    validate(result,len(weight));return result


class PrimeEngine(e.Engine):
    def __init__(self,cfg,layout,seed,expected):
        check(cfg['arch']['layers']==3,'architecture')
        super().__init__(cfg,layout,seed,'replay');self.base_start=self.start;self.priming=None
        check(self.start==expected,'control initialization')

    def update(self,data,batch):
        if self.step==0:
            check(self.priming is None and not self.opt.state,'priming twice')
            old_rng=torch.get_rng_state();self.priming=prime(self.student.tokens.weight,data.types)
            check(torch.equal(torch.get_rng_state(),old_rng) and not self.opt.state,'optimizer or stream drift')
        check(self.priming is not None,'missing lexical stage')
        super().update(data,batch)

    def snapshot(self,binding):
        validate(self.priming,self.student.tokens.num_embeddings)
        return dict(super().snapshot(binding),priming=self.priming)

    def restore(self,state,binding,want):
        meta=state.get('priming');validate(meta,self.student.tokens.num_embeddings)
        check(self.priming is None and self.step==0 and e.tensor_hash(self.student.tokens.weight)==meta['before'],'priming origin')
        super().restore({k:v for k,v in state.items() if k!='priming'},binding,want);self.priming=meta

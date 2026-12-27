"""Increase contextual depth while pairing the shared initialization and dropout.

Works with the unmodified fresh study controls. Extra RNG streams are indexed
by training seed, absolute update, and insertion slot, not wall time. Ordinary
WordPieceTransformer state_dict layout is retained for inference.
"""
import copy
import torch
from torch import nn
import engine
from frozen_cache import check, digest

SHARED={4:(0,1,3),6:(0,2,5)}


def stream(seed,step,slot):
    check(type(seed) is int and seed in (503,509,521),'seed')
    check(type(step) is int and -1<=step<5082 and type(slot) is int and 0<=slot<6,'stream index')
    return 700000000 + seed*100000 + (step+1)*8 + slot


class Insert(nn.TransformerEncoderLayer):
    def __init__(self,arch,seed,slot):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stream(seed,-1,slot))
            super().__init__(arch['width'],arch['heads'],arch['width']*2,arch['dropout'],
                             activation='gelu',batch_first=True,norm_first=False)
        self.slot=slot;self.seed=seed;self.update_id=None

    def forward(self,*args,**kwargs):
        if not self.training:return super().forward(*args,**kwargs)
        check(self.update_id is not None,'missing update index')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stream(self.seed,self.update_id,self.slot))
            return super().forward(*args,**kwargs)


class DepthEngine(engine.Engine):
    def __init__(self,cfg,layout,seed,depth,original_hash):
        check(type(depth) is int and depth in SHARED and cfg['arch']['layers']==3,'depth')
        check(0<layout.expanded<layout.total<=5082,'schedule')
        super().__init__(copy.deepcopy(cfg),layout,seed,'replay')
        check(self.start==original_hash,'control initialization')
        self.base_start=self.start;self.depth=depth;self.cfg['arch']['layers']=depth
        shared=SHARED[depth];check(shared[1]==(depth-1)//2 and shared[-1]==depth-1,'target positions')
        old=self.student.layers
        self.student.layers=nn.ModuleList([old[shared.index(i)] if i in shared else Insert(self.cfg['arch'],seed,i)
                                           for i in range(depth)])
        self.start=digest([engine.module_hash(self.student.state_dict()),engine.module_hash(self.head.state_dict())])
        self.set_phase(True)

    def update(self,data,batch):
        for block in self.student.layers:
            if isinstance(block,Insert):block.update_id=self.step
        super().update(data,batch)

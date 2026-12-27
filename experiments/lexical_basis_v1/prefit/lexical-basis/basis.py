"""Zero-start lexical sharing during training. The scored model is the unchanged PR54 Student."""
import math,hashlib,struct
from pathlib import Path
from collections import defaultdict,Counter
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
import numpy as np
import net_core as c
from frozen_cache import check,digest

TEACHER='7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa'
VOCAB='07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
START=104;LEFT='tokens.0.weight';SIDE='tokens.0.delta';MODES=('aligned','rotated')

def band(n):return int(n).bit_length()

def rotation(words,counts):
    groups=defaultdict(list);q=list(range(len(words)));check(len(words)==len(counts) and min(counts)>=0,'vocabulary counts')
    for i in range(START,len(words)):groups[words[i].startswith('##'),band(counts[i])].append(i)
    for group in groups.values():
        ids=sorted(group,key=lambda x:(hashlib.sha256(b'lexical-basis-v1:'+struct.pack('<i',x)).digest(),x));k=len(ids)//2
        for u,v in zip(ids,ids[k:]+ids[:k]):q[u]=v
    check(sorted(q)==list(range(len(words))) and q[:START]==list(range(START)),'permutation')
    for u,v in enumerate(q):check((words[u][:2]=='##')==(words[v][:2]=='##') and band(counts[u])==band(counts[v]),'frequency class')
    return q,len(groups)

def normalize(w):
    check(w.device.type=='cpu' and w.dim()==2 and w.shape[0]>START and w.dtype==torch.float32 and torch.isfinite(w).all(),'teacher input table')
    x=w.clone();x[:START].zero_();z=x[START:];z.sub_(z.mean(dim=0));norm=z.norm(dim=1,keepdim=True);check(norm.min()>0,'zero row');z.div_(norm);check(torch.max(abs(z.norm(dim=1)-1))<1e-5,'normalization');return x

def load(teacher,vocab,fit):
    words=c.prior.pin(vocab,VOCAB).read_text().splitlines();check(len(words)==30522,'vocab length')
    with safe_open(c.prior.pin(teacher,TEACHER),framework='pt',device='cpu') as f:
        w=f.get_tensor('distilbert.embeddings.word_embeddings.weight');check(w.shape==(30522,768),'embedding dimensions');z=normalize(w)
        # Verify each centered, normalized row by an independent float64 reconstruction.
        a=w.numpy();center=a[START:].mean(0,dtype=np.float64);gap=0.
        for j in range(START,len(words),384):
            x=a[j:j+384].astype('f8')-center;x/=np.linalg.norm(x,axis=1)[:,None];gap=max(gap,float(np.max(abs(x-z[j:j+384].numpy()))))
        check(gap<1e-5,'basis discrepancy');del w,a
    counts=np.zeros(len(words),dtype='i8')
    for row in fit['x']:
        check(row[0]==101 and row[-1]==102 and min(row[1:-1])>=START,'training IDs');np.add.at(counts,row[1:-1],1)
    q,g=rotation(words,counts);real=z;sham=z[torch.tensor(q)];swapped=np.array(q)!=np.arange(len(q));check(np.count_nonzero(swapped)>29000 and torch.equal(sham[torch.tensor(np.argsort(q))],real),'sham alignment')
    # Verify the actual permutation independently in digest order within each bucket.
    pools=defaultdict(list)
    for i in sorted(range(START,len(words)),key=lambda i:hashlib.sha256(b'lexical-basis-v1:'+i.to_bytes(4,'little',signed=True)).hexdigest()):
        n=int(counts[i]);pools[(words[i][:2]=='##',0 if not n else math.floor(math.log2(n))+1)].append(i)
    for ids in pools.values():check(np.array_equal(np.array(q)[ids],np.roll(np.asarray(ids),-(len(ids)//2))),'independent permutation')
    check(len(pools)==g,'strata');stats=dict(teacher=TEACHER,vocabulary=VOCAB,shape=list(real.shape),counts=c.arrayhash(counts),permutation=c.arrayhash(q),positions=int(counts.sum()),
        moved_ids=int(swapped.sum()),moved_positions=int(counts[swapped].sum()),strata=g,max_abs_unit_error=gap,basis_digests={k:c.tensorhash(v) for k,v in zip(MODES,(real,sham))})
    return dict(aligned=real,rotated=sham),stats

class Additive(nn.Module):
    def __init__(self,emb,z):
        super().__init__();check(z.shape[0]==emb.num_embeddings and not z.requires_grad and z.dtype==emb.weight.dtype,'basis rows');self.weight=emb.weight;self.register_buffer('basis',z,persistent=False);self.delta=nn.Parameter(torch.zeros(z.shape[1],emb.embedding_dim))
    def forward(self,ids):
        return F.embedding(ids,self.weight,padding_idx=0)+F.embedding(ids,self.basis)@self.delta

def start(seed,z):
    m,unused=c.construct(seed);del unused;initial=c.weights(m.state_dict());m.tokens[0]=Additive(m.tokens[0],z);check(not m.tokens[0].delta.count_nonzero() and SIDE in m.state_dict(),'zero start');opt=torch.optim.AdamW(m.parameters(),lr=c.RATE,weight_decay=c.DECAY,fused=True);return m,opt,initial

@torch.no_grad()
def fold(model):
    weights=dict(model.state_dict());base=weights[LEFT];delta=weights.pop(SIDE);z=model.tokens[0].basis
    check(torch.isfinite(base).all() and torch.isfinite(delta).all() and not z[:START].count_nonzero(),'merge inputs')
    out=torch.empty_like(base);worst=0.;change=0.
    for j in range(0,len(base),256):
        ix=slice(j,j+256);out[ix]=base[ix]+z[ix]@delta
        reference=base[ix].numpy().astype('f8')+z[ix].numpy().astype('f8')@delta.numpy().astype('f8');worst=max(worst,float(np.max(abs(reference-out[ix].numpy()))));change+=float((out[ix]-base[ix]).double().square().sum())
    check(worst<=1e-5 and torch.equal(base[:START],out[:START]) and torch.isfinite(out).all(),'fold accuracy');weights[LEFT]=out
    return weights,dict(folded=c.weights(weights),max_abs_error=worst,update_l2=math.sqrt(change),shared_l2=float(delta.double().norm()),rows=len(out),parameters=sum(v.numel() for v in weights.values()))

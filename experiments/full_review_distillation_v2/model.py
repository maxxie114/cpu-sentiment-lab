"""Small random-weight hierarchical Transformer. Every token and chunk is retained."""
import math
import torch
from torch import nn
from torch.nn import functional as F

ARCH=dict(vocab_size=30522,embedding=64,width=96,heads=4,chunk_layers=2,dropout=.10,chunk_size=128,position_scale=.05)

def positions(n,width,device,dtype):
    at=torch.arange(n,device=device,dtype=torch.float32)[:,None]
    scale=torch.exp(torch.arange(0,width,2,device=device,dtype=torch.float32)*(-math.log(10000.)/width))
    pe=torch.zeros((n,width),device=device);pe[:,0::2]=torch.sin(at*scale);pe[:,1::2]=torch.cos(at*scale)
    return pe.to(dtype)

class ReviewTransformer(nn.Module):
    def __init__(self,**arch):
        super().__init__();self.arch=arch;w=arch['width']
        self.words=nn.Embedding(arch['vocab_size'],arch['embedding'],padding_idx=0)
        self.project=nn.Linear(arch['embedding'],w,bias=False);self.norm=nn.LayerNorm(w);self.drop=nn.Dropout(arch['dropout'])
        self.chunks=nn.ModuleList(nn.TransformerEncoderLayer(w,arch['heads'],w*4,arch['dropout'],activation='gelu',batch_first=True,norm_first=True) for _ in range(arch['chunk_layers']))
        self.chunk_pool=nn.Sequential(nn.LayerNorm(2*w),nn.Linear(2*w,w),nn.GELU())
        self.review=nn.TransformerEncoderLayer(w,arch['heads'],w*2,arch['dropout'],activation='gelu',batch_first=True,norm_first=True)
        self.head=nn.Sequential(nn.LayerNorm(2*w),nn.Linear(2*w,w),nn.GELU(),nn.Dropout(arch['dropout']),nn.Linear(w,1))
        nn.init.normal_(self.words.weight,std=.04)
        with torch.no_grad():self.words.weight[0].zero_()
    def forward(self,ids,mask,counts):
        x=self.project(self.words(ids));x=self.drop(self.norm(x+positions(x.shape[1],x.shape[2],x.device,x.dtype)*self.arch['position_scale']))
        for layer in self.chunks:x=layer(x,src_key_padding_mask=~mask)
        mean=x.masked_fill(~mask[:,:,None],0).sum(1)/mask.sum(1)[:,None]
        pooled=self.chunk_pool(torch.cat((x[:,0],mean),-1));maximum=max(counts);parts=[];start=0
        for n in counts:parts.append(F.pad(pooled[start:start+n],(0,0,0,maximum-n)));start+=n
        assert start==len(pooled)
        docs=torch.stack(parts);valid=torch.arange(maximum,device=ids.device)[None,:]<torch.tensor(counts,device=ids.device)[:,None]
        docs=docs+positions(maximum,docs.shape[2],docs.device,docs.dtype)*self.arch['position_scale'];docs=self.review(docs,src_key_padding_mask=~valid)
        avg=docs.masked_fill(~valid[:,:,None],0).sum(1)/valid.sum(1)[:,None];mx=docs.masked_fill(~valid[:,:,None],-torch.inf).amax(1)
        return self.head(torch.cat((avg,mx),-1)).squeeze(-1)

def pack(sequences,device,chunk_size=128):
    rows=[];counts=[]
    for seq in sequences:
        seq=list(map(int,seq));parts=[seq[i:i+chunk_size-2] for i in range(0,len(seq),chunk_size-2)] or [[100]]
        counts.append(len(parts));rows.extend([[101,*part,102] for part in parts])
    width=max(map(len,rows));ids=torch.tensor([r+[0]*(width-len(r)) for r in rows],dtype=torch.long,device=device)
    return ids,ids.ne(0),counts

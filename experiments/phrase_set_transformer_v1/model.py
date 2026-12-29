"""Teacher-free set-attention Transformer over phrase IDs. No lexical-score bypass."""
import torch
from torch import nn

class PhraseTransformer(nn.Module):
    def __init__(self,vocab_size,embedding=32,width=64,heads=4,queries=8,layers=2,dropout=0.0):
        super().__init__()
        self.words=nn.Embedding(vocab_size,embedding,padding_idx=0)
        nn.init.normal_(self.words.weight,std=.02)
        with torch.no_grad():self.words.weight[0].zero_()
        self.project=nn.Linear(embedding,width)
        self.queries=nn.Parameter(torch.randn(queries,width)*.02)
        self.attention=nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        self.length=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width))
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(width,heads,width*4,dropout,activation='gelu',batch_first=True,norm_first=True) for _ in range(layers))
        self.head=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,ids):
        mask=ids.ne(0)
        count=mask.sum(1).clamp_min(1).float()
        x=self.project(self.words(ids))
        query=self.queries[None,:,:].expand(len(ids),-1,-1)
        h,_=self.attention(query,x,x,key_padding_mask=~mask,need_weights=False)
        lengths=torch.stack((torch.log1p(count),count.rsqrt(),count.sqrt()/32),-1)
        h=query+h*count.sqrt()[:,None,None]+self.length(lengths)[:,None,:]
        for layer in self.layers:h=layer(h)
        return self.head(h.mean(1)).squeeze(-1)


def pack(sequences,device):
    width=max(map(len,sequences))
    ids=torch.zeros((len(sequences),width),dtype=torch.long)
    for i,s in enumerate(sequences):ids[i,:len(s)]=torch.as_tensor(s,dtype=torch.long)
    return ids.to(device)

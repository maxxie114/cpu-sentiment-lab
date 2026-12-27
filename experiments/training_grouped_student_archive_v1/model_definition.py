"""PR77 archival class definitions only. No inference, checkpoint selection or initialization on import."""
import torch
from torch import nn

class WordPieceTransformer(nn.Module):
    def __init__(self,vocab_size,width,layers,heads,max_len,dropout):
        super().__init__()
        self.tokens=nn.Embedding(vocab_size,width,padding_idx=0)
        self.positions=nn.Embedding(max_len,width)
        self.norm=nn.LayerNorm(width)
        self.drop=nn.Dropout(dropout)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(width,heads,width*2,dropout,
                                  activation='gelu',batch_first=True,norm_first=False) for _ in range(layers))
        self.classifier=nn.Sequential(nn.LayerNorm(width*3),nn.Linear(width*3,width),nn.GELU(),
                                      nn.Dropout(dropout),nn.Linear(width,2))
        nn.init.normal_(self.tokens.weight,std=.055)
        nn.init.normal_(self.positions.weight,std=.035)
        with torch.no_grad():
            self.tokens.weight[0].zero_()

    def forward(self,ids,mask,features=False):
        pos=torch.arange(ids.shape[1],device=ids.device)
        raw=self.tokens(ids)
        x=self.drop(self.norm(raw+self.positions(pos)))
        halfway=None
        for i,layer in enumerate(self.layers):
            x=layer(x,src_key_padding_mask=~mask)
            if i==(len(self.layers)-1)//2:
                halfway=x
        valid=mask.unsqueeze(-1)
        mean=x.masked_fill(~valid,0).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        maximum=x.masked_fill(~valid,-torch.inf).amax(1)
        maximum=torch.where(valid.any(1),maximum,0.)
        out=self.classifier(torch.cat((x[:,0],mean,maximum),dim=-1))
        return (out,halfway,x) if features else out


class Student(WordPieceTransformer):
    def __init__(self,lexical,**arch):
        super().__init__(**arch)
        embed=nn.Embedding(arch['vocab_size'],lexical,padding_idx=0);nn.init.normal_(embed.weight,std=.055)
        with torch.no_grad():embed.weight[0].zero_()
        self.tokens=nn.Sequential(embed,nn.Linear(lexical,arch['width'],bias=False))


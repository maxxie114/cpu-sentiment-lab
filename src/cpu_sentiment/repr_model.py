"""Standalone random-init WordPiece Transformer and train-only feature objectives."""
import torch
from torch import nn
from torch.nn import functional as F

from .kd_cache import ASSETS
from .data import sha256

KIND='wordpiece_repr_v1'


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


def read_tokenizer(folder):
    from transformers import BertTokenizerFast
    if sha256(folder/'vocab.txt')!=ASSETS['vocab.txt']:
        raise ValueError('Unexpected WordPiece vocabulary hash')
    return BertTokenizerFast(vocab_file=str(folder/'vocab.txt'),do_lower_case=True,
                             model_max_length=64,strip_accents=None)


def feature_loss(student,target,mask):
    """Token cosine plus extra weight on [CLS]; padded columns do not enter either loss."""
    distance=1-F.cosine_similarity(student,target.detach().float(),dim=-1,eps=1e-6)
    mean=distance.masked_fill(~mask,0).sum()/mask.sum().clamp_min(1)
    cls=distance[:,0].masked_fill(~mask[:,0],0).sum()/mask[:,0].sum().clamp_min(1)
    return .65*mean+.35*cls


def distill_loss(student,teacher,cfg):
    temp=cfg['temperature']
    cap=cfg['teacher_margin_cap']
    diff=(teacher[:,1]-teacher[:,0]).detach().clamp(-cap,cap)
    target=torch.stack((-diff/2,diff/2),dim=-1)
    return F.kl_div(F.log_softmax(student/temp,dim=-1),F.softmax(target/temp,dim=-1),
                    reduction='batchmean')*temp**2


class FeatureHead(nn.Module):
    def __init__(self,width,rank):
        super().__init__()
        self.intermediate=nn.Linear(width,rank,bias=False)
        self.last=nn.Linear(width,rank,bias=False)

    def forward(self,middle,last,target,mask):
        return .5*(feature_loss(self.intermediate(middle),target[:,:,0],mask)+
                   feature_loss(self.last(last),target[:,:,1],mask))

"""Development-only SST sentence experiment: ordinal auxiliary loss with neutral train rows."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from .data import HASHES, Row, sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_train import evaluate, save
from .scratch_data import key
from .scratch_plus import batches, hashes, tensor_batch
from .util import cpu, get_json, put_json, seed_all


class OrdinalHead(nn.Module):
    def __init__(self,width):
        super().__init__(); self.score=nn.Linear(2*width,1); self.first=nn.Parameter(torch.tensor(-1.)); self.deltas=nn.Parameter(torch.zeros(3))

    def forward(self,tokens,mask):
        v=mask.unsqueeze(-1)
        mean=(tokens*v).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        score=self.score(torch.cat((tokens[:,0],mean),dim=-1))
        cut=self.first+torch.cat((self.first.new_zeros(1),F.softplus(self.deltas).cumsum(0)))
        return score-cut


def ordinal_targets(y):
    return (y[:,None]>torch.arange(4,device=y.device)[None,:]).float()


def read_fine_train(path):
    if path.name!='stsa.fine.train' or sha256(path)!=HASHES[path.name]:raise ValueError('Expected exact fine SST training file')
    rows=[]
    for i,text in enumerate(path.read_text().splitlines(),1):
        lab,text=text.split(maxsplit=1); rows.append((f'train:{i}',text,int(lab)))
    if len(rows)!=8544 or set(z for _,_,z in rows)!=set(range(5)):raise ValueError('Unexpected SST fine training counts')
    return rows


def corpus(data,tok,prior):
    _,roots,internal,dev,_,_=inputs(data,prior)
    fine=read_fine_train(data/'sst'/'stsa.fine.train')
    label={i:j for i,_,j in fine}
    fit=[(r.id,r.text,label[r.id]) for r in roots]
    if any(y==2 or (y>2)!=bool(r.label) for r,(_,_,y) in zip(roots,fit)):raise ValueError('SST label misaligned')
    excluded={key(r.text) for r in roots+internal+dev}
    for _,t,l in fine:
        if l!=2:excluded.add(key(t))
    neutral=[]
    for i,t,y in fine:
        k=key(t)
        if y==2 and k not in excluded:
            neutral.append((i,t,y)); excluded.add(k)
    seq=teacher_tokens(tok,[Row(i,t,y) for i,t,y in fit+neutral],prior['max_length'])
    tr=[(s,y) for s,(_,_,y) in zip(seq,fit+neutral)]
    ev=lambda rows:list(zip(teacher_tokens(tok,rows,prior['max_length']),[r.label for r in rows]))
    return tr,ev(internal),ev(dev),len(fit),dict(polar=len(fit),neutral=len(neutral),fine_counts=dict(Counter(y for _,y in tr)),dev=len(dev),internal=len(internal))


@torch.inference_mode()
def anchor_logits(model,data,batch):
    out=[]; model.eval()
    for ix in batches(data,batch):
        ids,mask,_=tensor_batch(data,ix); out.append(model(ids,mask))
    return torch.cat(out)


def checkpoint(path,state):
    tmp=path.with_suffix('.part'); torch.save(state,tmp); tmp.replace(path)


def fit(a,arm,base,tokenizer,tr,iv,dv,anchors,polar,cfg):
    run=a.out/arm; run.mkdir(exist_ok=True); done=run/'done.json'
    if done.exists():
        y=get_json(done)
        if hashes(run/'bundle')!=y['bundle_sha256']:raise ValueError('SST ordinal bundle changed')
        return y
    seed_all(cfg['seed']); model,_,meta=load_bundle(base); h=OrdinalHead(meta['arch']['width'])
    opt=torch.optim.AdamW(list(model.parameters())+list(h.parameters()),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    state=run/'resume.pt'; hist=[]; epoch=1; step=0; spent=0.
    if state.exists():
        p=torch.load(state,weights_only=True,map_location='cpu'); model.load_state_dict(p['model']); h.load_state_dict(p['head']); opt.load_state_dict(p['optimizer']); torch.random.set_rng_state(p['rng']); epoch=p['epoch']; step=p['step']; hist=p['history']; spent=p['seconds']
    started=time.monotonic()
    def persist(e,j):
        checkpoint(state,dict(model=model.state_dict(),head=h.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),epoch=e,step=j,history=hist,seconds=spent+time.monotonic()-started))
    for ep in range(epoch,cfg['epochs']+1):
        steps=batches(tr,cfg['batch'],cfg['seed']+ep); model.train(); h.train(); start=time.monotonic()
        for j,ix in enumerate(steps):
            if ep==epoch and j<step:continue
            ids,mask,fine=tensor_batch(tr,ix); take=fine.ne(2); logits,_,z=model(ids,mask,features=True)
            losses=[]
            if bool(take.any()):
                p=logits[take]; hard=F.cross_entropy(p,(fine[take]>2).long())
                if arm!='binary-replay':
                    ix_t=torch.as_tensor(ix)[take]; teacher=anchors[ix_t]; temp=cfg['anchor_temperature']; q=cfg['anchor_weight']
                    hard=(1-q)*hard + q*temp**2*F.kl_div(F.log_softmax(p/temp,dim=-1),F.softmax(teacher/temp,dim=-1),reduction='batchmean')
                losses.append(hard)
            if arm.startswith('ordinal'):
                keep=take if arm=='ordinal-polar' else torch.ones_like(take)
                if bool(keep.any()):losses.append(cfg['ordinal_weight']*F.binary_cross_entropy_with_logits(h(z[keep],mask[keep]),ordinal_targets(fine[keep])))
            if losses:
                opt.zero_grad(set_to_none=True); sum(losses).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            if (j+1)%32==0:persist(ep,j+1)
        r=dict(epoch=ep,internal=evaluate(model,iv,cfg['batch']),seconds=time.monotonic()-start,scheduled_batches=len(steps)); hist.append(r)
        persist(ep+1,0); put_json(run/'history.json',hist); print(arm,ep,r['internal']['accuracy'],round(r['seconds'],2),flush=True)
    dev=evaluate(model,dv,cfg['batch'])
    save(run/'bundle',model,base,dict(meta,research=dict(arm=arm,phase='SST dev-only',init='continued previously random-init student',base_freeze_sha256=cfg['base_freeze_sha256'])))
    y=dict(arm=arm,history=hist,dev=dev,charged_checkpoint_seconds=spent+time.monotonic()-started,bundle_sha256=hashes(run/'bundle'))
    put_json(done,y); print(arm,'SST DEV',dev['accuracy'],flush=True); return y


def run(a):
    cfg=get_json(a.config); prior=get_json(a.prior_config); cpu(1); a.out.mkdir(parents=True,exist_ok=True)
    fp=a.prior_run/'refinement-freeze.json'
    if sha256(fp)!=cfg['base_freeze_sha256']:raise ValueError('Wrong frozen historical base')
    f=get_json(fp)['deployment']; base=a.prior_run/f['record']['bundle']
    if hashes(base)!=f['bundle_sha256']:raise ValueError('Historical bundle changed')
    lock=dict(source=sha256(Path(__file__)),config=sha256(a.config),prior_config=sha256(a.prior_config),base=cfg['base_freeze_sha256'])
    lp=a.out/'lock.json'
    if lp.exists() and get_json(lp)!=lock:raise ValueError('Ordinal lock changed')
    put_json(lp,lock); model,tok,_=load_bundle(base); tr,iv,dv,n,audit=corpus(a.data,tok,prior)
    put_json(a.out/'audit.json',audit); baseline=evaluate(model,dv,cfg['batch']); print('SST DEV baseline',baseline['accuracy'],'corpus',audit,flush=True)
    anchors=anchor_logits(model,tr[:n],cfg['batch']); del model
    runs=[fit(a,arm,base,tok,tr,iv,dv,anchors,n,cfg) for arm in cfg['arms']]
    put_json(a.out/'report.json',dict(lock=lock,audit=audit,baseline=baseline,runs=runs,test_opened=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('prior-run','data','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-ordinal-v1.json'))
    p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    run(p.parse_args())


if __name__=='__main__':main()

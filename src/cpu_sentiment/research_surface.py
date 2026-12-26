"""SST dev-only, matched dropout vs label-invariant PTB surface consistency."""
import argparse
import re
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import Row,sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_train import evaluate,save
from .research_ordinal import checkpoint
from .scratch_plus import batches,hashes,tensor_batch
from .util import cpu,get_json,put_json,seed_all


def detokenize(text):
    changes={'-lrb-':'(','-rrb-':')','-lsb-':'[','-rsb-':']','-lcb-':'{','-rcb-':'}'}
    text=re.sub(r'(?<!\S)-(?:lrb|rrb|lsb|rsb|lcb|rcb)-(?!\S)',lambda m:changes[m.group().lower()],text,flags=re.I)
    text=re.sub(r"(?<=\w)\s+(n['’]t|['’](?:s|d|ll|m|re|ve))\b",r'\1',text,flags=re.I)
    text=re.sub(r'\s+([,.;:!?\)\]\}])',r'\1',text)
    return re.sub(r'([\(\[\{])\s+',r'\1',text)


def sym_kl(a,b):
    return .5*(F.kl_div(F.log_softmax(a,-1),b.detach().softmax(-1),reduction='batchmean')+
               F.kl_div(F.log_softmax(b,-1),a.detach().softmax(-1),reduction='batchmean'))


def train_arm(a,arm,base,tr,view,iv,dv,cfg):
    d=a.out/arm;d.mkdir(exist_ok=True); done=d/'done.json'
    if done.exists():
        r=get_json(done)
        if hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Changed surface bundle')
        return r
    seed_all(cfg['seed']); m,_,meta=load_bundle(base); opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=.02)
    s=d/'resume.pt'; ep0=1; j0=0; hist=[]; used=0.
    if s.exists():
        p=torch.load(s,map_location='cpu',weights_only=True); m.load_state_dict(p['model']);opt.load_state_dict(p['opt']);torch.random.set_rng_state(p['rng']);ep0=p['epoch'];j0=p['position'];hist=p['history'];used=p['seconds']
    start=time.monotonic()
    def persist(e,j):checkpoint(s,dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.random.get_rng_state(),epoch=e,position=j,history=hist,seconds=used+time.monotonic()-start))
    for e in range(ep0,cfg['epochs']+1):
        t=time.monotonic(); m.train()
        for j,ix in enumerate(batches(tr,cfg['batch'],cfg['seed']+e)):
            if e==ep0 and j<j0:continue
            ids,mask,y=tensor_batch(tr,ix); ids2,mask2,y2=tensor_batch(view,ix)
            if not torch.equal(y,y2):raise ValueError('Unaligned surface labels')
            opt.zero_grad(set_to_none=True); p=m(ids,mask); q=m(ids2,mask2)
            loss=.5*(F.cross_entropy(p,y)+F.cross_entropy(q,y))+cfg['kl_weight']*sym_kl(p,q)
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
            if (j+1)%32==0:persist(e,j+1)
        hist.append(dict(epoch=e,internal=evaluate(m,iv,cfg['batch']),seconds=time.monotonic()-t));persist(e+1,0)
        print(arm,e,hist[-1]['internal']['accuracy'],round(hist[-1]['seconds'],2),flush=True)
    dev=evaluate(m,dv,cfg['batch']);save(d/'bundle',m,base,dict(meta,research=dict(arm=arm,phase='SST dev-only surface consistency',lineage='continued previous random-init student')))
    r=dict(arm=arm,history=hist,dev=dev,charged_checkpoint_seconds=used+time.monotonic()-start,bundle_sha256=hashes(d/'bundle'))
    put_json(done,r); print(arm,'SST dev',dev['accuracy'],flush=True);return r


def run(a):
    cfg=get_json(a.config); ordinal=get_json(a.ordinal_config); pri=get_json(a.prior_config); cpu(1); a.out.mkdir(parents=True,exist_ok=True)
    f=a.prior_run/'refinement-freeze.json'
    if sha256(f)!=ordinal['base_freeze_sha256']:raise ValueError('Historical base freeze changed')
    q=get_json(f)['deployment']; base=a.prior_run/q['record']['bundle']
    if hashes(base)!=q['bundle_sha256']:raise ValueError('Historical base weights changed')
    lock=dict(source=sha256(Path(__file__)),protocol=sha256(a.config),ordinal=sha256(a.ordinal_config),prior=sha256(a.prior_config),base=sha256(f))
    l=a.out/'lock.json'
    if l.exists() and get_json(l)!=lock:raise ValueError('Surface lock changed')
    put_json(l,lock); m,tok,_=load_bundle(base); _,fit,internal,dev,_,_=inputs(a.data,pri)
    def encode(rows):return list(zip(teacher_tokens(tok,rows,pri['max_length']),[r.label for r in rows]))
    tr=encode(fit); aug=encode([Row(r.id,detokenize(r.text),r.label) for r in fit]);iv=encode(internal);dv=encode(dev)
    audit=dict(polar_rows=len(fit),text_changed=sum(detokenize(r.text)!=r.text for r in fit),tokens_changed=sum(a[0]!=b[0] for a,b in zip(tr,aug)))
    b=evaluate(m,dv,cfg['batch']); del m
    print('SST surface audit',audit,'baseline',b['accuracy'],flush=True)
    runs=[train_arm(a,arm,base,tr,tr if arm=='dropout-control' else aug,iv,dv,cfg) for arm in cfg['arms']]
    put_json(a.out/'report.json',dict(lock=lock,audit=audit,baseline=b,runs=runs,test_opened=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','prior-run','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-surface-v1.json')); p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json')); p.add_argument('--ordinal-config',type=Path,default=Path('configs/research-sst-ordinal-v1.json'))
    run(p.parse_args())


if __name__=='__main__':main()

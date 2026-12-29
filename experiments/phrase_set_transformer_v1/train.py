"""Bounded teacher imitation then no-regression supervised refinement."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from model import PhraseTransformer,pack
from prepare import read,save,sha

class Corpus:
 def __init__(self,folder):
  ready=read(folder/'ready.json')
  for n,h in ready['files'].items():assert sha(folder/n)==h
  self.info=read(folder/'audit.json');self.tokens=np.load(folder/'tokens.npy',mmap_mode='r');self.offsets=np.load(folder/'offsets.npy',mmap_mode='r')
  self.y=np.load(folder/'labels.npy');self.teacher=np.load(folder/'teacher.npy');self.length=np.diff(self.offsets)
  self.aux=np.load(folder/'aux-targets.npy')
 def seq(self,i):return self.tokens[self.offsets[i]:self.offsets[i+1]]

class Pools:
 def __init__(self,groups,seed):self.groups=groups;self.rng=np.random.default_rng(seed);self.pending={k:[] for k in groups}
 def take(self,name,n):
  ans=[]
  while len(ans)<n:
   if not self.pending[name]:self.pending[name]=self.rng.permutation(np.arange(*self.groups[name])).tolist()
   i=self.pending[name].pop()
   if i in ans:self.pending[name].insert(0,i)
   else:ans.append(i)
  return ans

def batches(c,ids,budget):
 batch=[];maximum=0
 for i in ids:
  n=int(c.length[i]);new=max(maximum,n)
  if batch and (new*(len(batch)+1)>budget or len(batch)>=64):yield batch;batch=[];maximum=0
  batch.append(i);maximum=max(maximum,n)
 if batch:yield batch

@torch.inference_mode()
def evaluate(model,c,device,budget,folder,prefix):
 model.eval();result={}
 for domain in ('sst','imdb'):
  lo,hi=c.info['groups'][domain+'_dev'];values=[]
  for ix in batches(c,range(lo,hi),budget):values.extend(model(pack([c.seq(i) for i in ix],device)).float().cpu().tolist())
  z=np.asarray(values,dtype=np.float64);y=c.y[lo:hi];t=c.teacher[lo:hi]
  assert np.isfinite(z).all()
  np.savez_compressed(folder/f'{prefix}-{domain}.npz',logits=z,labels=y,teacher=t)
  result[domain]=dict(n=len(y),correct=int(((z>0)==y).sum()),accuracy=float(((z>0)==y).mean()),loss=float(np.mean(np.logaddexp(0,z)-y*z)),agreement=float(((z>0)==(t>0)).mean()),margin_mse=float(np.mean((z-np.clip(t,-8,8))**2)))
 result['mean_accuracy']=sum(result[d]['accuracy'] for d in ('sst','imdb'))/2
 result['mean_loss']=sum(result[d]['loss'] for d in ('sst','imdb'))/2
 result['minimum_agreement']=min(result[d]['agreement'] for d in ('sst','imdb'))
 result['mean_mse']=sum(result[d]['margin_mse'] for d in ('sst','imdb'))/2
 return result

def weights(model,path):save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(path))

def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);a=p.parse_args();w=a.work;cfg=read(Path(__file__).with_name('config.json'))
 if (w/'training-freeze.json').exists():raise RuntimeError('Preserve prior run; do not overwrite or silently restart')
 c=Corpus(w/'data');device='cuda';torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False)
 assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.30);torch.manual_seed(cfg['seed'])
 arch={k:cfg[k] for k in ('embedding','width','heads','queries','layers','dropout')};arch['vocab_size']=c.info['vocab_size']
 sources={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json','.md')}
 freeze=dict(config=cfg,arch=arch,sources=sources,data_ready_sha256=sha(w/'data/ready.json'),seed=cfg['seed'],created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),test_labels_loaded=False)
 save(w/'training-freeze.json',freeze)
 predictions=w/'validation';predictions.mkdir();checkpoint=w/'checkpoints';checkpoint.mkdir()
 model=PhraseTransformer(**arch).to(device);aux=nn.Linear(cfg['embedding'],4).to(device)
 opt=torch.optim.AdamW(list(model.words.parameters())+list(aux.parameters()),lr=cfg['warm_lr'],weight_decay=0)
 target=torch.tensor(c.aux,device=device);rng=np.random.default_rng(cfg['seed']);start=time.monotonic();last=start
 for step in range(cfg['warm_steps']):
  ix=torch.as_tensor(rng.integers(0,len(c.aux),cfg['warm_batch']),device=device)
  opt.zero_grad(set_to_none=True);loss=F.mse_loss(aux(model.words(ix+1)),target[ix]);loss.backward();torch.nn.utils.clip_grad_norm_(list(model.words.parameters())+list(aux.parameters()),5.,error_if_nonfinite=True);opt.step()
  if (step+1)%250==0:print('FEATURE WARM',step+1,float(loss.detach()),'seconds',time.monotonic()-start,flush=True)
 with torch.inference_mode():
  errors=[]
  for begin in range(0,len(c.aux),8192):
   ids=torch.arange(begin,min(begin+8192,len(c.aux)),device=device);errors.append(float(((aux(model.words(ids+1))-target[ids])**2).sum()))
 warm_mse=sum(errors)/(len(c.aux)*4)
 save(w/'warm.json',dict(steps=cfg['warm_steps'],standardized_feature_mse=warm_mse,seconds=time.monotonic()-start,training_only=True))
 weights(model,checkpoint/'warm.safetensors');save_file(aux.state_dict(),str(checkpoint/'warm-aux.safetensors'))
 print('FEATURE WARM COMPLETE',warm_mse,flush=True);del opt
 candidates=[]
 def fit(name,steps,preserve,lr):
  opt=torch.optim.AdamW(list(model.parameters())+list(aux.parameters()),lr=lr,weight_decay=.001)
  pools=Pools({k:c.info['groups'][k] for k in cfg['logical_batch']},cfg['seed']+1)
  gen=np.random.default_rng(cfg['seed']+2);history=[];tic=time.monotonic();running=0.
  for step in range(steps):
   if time.monotonic()-start>cfg['wall_hours']*3600:
    weights(model,checkpoint/(name+'-time-limit.safetensors'));raise TimeoutError('Time ceiling reached; no silent continuation')
   model.train();torch.manual_seed(cfg['seed']+step+1)
   ix=[]
   for group,count in cfg['logical_batch'].items():ix.extend(pools.take(group,count))
   assert len(ix)==64 and len(set(ix))==64
   opt.zero_grad(set_to_none=True)
   warm=max(1,int(steps*.05));factor=(step+1)/warm if step<warm else .1+.45*(1+math.cos(math.pi*(step-warm)/(steps-warm)))
   for g in opt.param_groups:g['lr']=lr*factor
   for batch in batches(c,ix,cfg['token_budget']):
    with torch.autocast(device_type=device,dtype=torch.bfloat16):
     z=model(pack([c.seq(i) for i in batch],device)).float()
     t=torch.as_tensor(np.clip(c.teacher[batch],-8,8),device=device)
     if preserve is None:loss=((z-t)**2).sum()/64
     else:
      label=torch.as_tensor(c.y[batch],device=device,dtype=torch.float32)
      goal=torch.where(label>=0,label,torch.sigmoid(t))
      loss=(F.binary_cross_entropy_with_logits(z,goal,reduction='none')+preserve*(z-t)**2).sum()/64
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite document loss')
    loss.backward();running+=float(loss.detach())
   sample=torch.as_tensor(gen.integers(0,len(c.aux),cfg['aux_batch']),device=device)
   auxiliary=cfg['aux_weight']*F.mse_loss(aux(model.words(sample+1)),target[sample]);auxiliary.backward()
   torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(aux.parameters()),1.,error_if_nonfinite=True);opt.step()
   if (step+1)%100==0:print('TRAIN',json.dumps(dict(arm=name,step=step+1,total=steps,loss=running/(step+1),seconds=time.monotonic()-tic)),flush=True)
   if (step+1)%cfg['eval_every']==0:
    path=checkpoint/f'{name}-{step+1}.safetensors';weights(model,path);ap=checkpoint/f'{name}-{step+1}-aux.safetensors';save_file(aux.state_dict(),str(ap))
    metric=evaluate(model,c,device,cfg['token_budget'],predictions,f'{name}-{step+1}')
    record=dict(arm=name,step=step+1,validation=metric,file=str(path),aux_file=str(ap),weights_sha256=sha(path),seconds=time.monotonic()-tic)
    history.append(record);save(w/(name+'-history.json'),history)
    torch.save(dict(model=model.state_dict(),auxiliary=aux.state_dict(),optimizer=opt.state_dict(),step=step+1),w/(name+'-last-state.pt'))
    print('VALIDATION',json.dumps(record),flush=True)
  return history
 history=fit('imitation',cfg['distill_steps'],None,cfg['learning_rate'])
 best=min(history,key=lambda r:(-r['validation']['minimum_agreement'],r['validation']['mean_mse'],r['step']))
 m=best['validation'];tv=c.info['teacher_validation']
 passed=m['imdb']['agreement']>=.98 and m['sst']['agreement']>=.97 and all(m[d]['accuracy']>=tv[d]['accuracy']-.005 for d in ('imdb','sst'))
 save(w/'imitation-gate.json',dict(passed=passed,selected=best,teacher_validation=tv))
 if not passed:
  save(w/'complete.json',dict(status='imitation_screen_failed',test_opened=False,selected=best,seconds=time.monotonic()-start));print('STOP: imitation screen failed; no test scoring or refinement.',flush=True);return
 candidates.append(best)
 for preserve in cfg['refine_weights']:
  model.load_state_dict(load_file(best['file']));aux.load_state_dict(load_file(best['aux_file']))
  name='refine-'+str(preserve);candidates.extend(fit(name,cfg['refine_steps'],preserve,cfg['refine_learning_rate']))
 eligible=[r for r in candidates if all(r['validation'][d]['correct']>tv[d]['correct'] for d in ('imdb','sst'))]
 if not eligible:
  save(w/'complete.json',dict(status='no_candidate_beats_teacher_on_both_validation_sets',test_opened=False,seconds=time.monotonic()-start));print('STOP: no candidate beats both validation baselines.',flush=True);return
 best=min(eligible,key=lambda r:(-min(r['validation'][d]['accuracy']-tv[d]['accuracy'] for d in ('imdb','sst')),-r['validation']['mean_accuracy'],r['validation']['mean_loss'],r['step'],r['arm']))
 save(w/'nomination.json',dict(selected=best,training_freeze_sha256=sha(w/'training-freeze.json'),selected_before_test=True))
 save(w/'training-complete.json',dict(status='nominated',seconds=time.monotonic()-start))
 print('NOMINATED',json.dumps(best),flush=True)
if __name__=='__main__':main()

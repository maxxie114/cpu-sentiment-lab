"""Two fixed phrase-dropout arms; one averaged candidate each, validation gates."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'experiments/phrase_set_transformer_v1'
sys.path.insert(0,str(SOURCE))
# Load the parent training helpers under a unique name: this file is also train.py.
import importlib.util
spec=importlib.util.spec_from_file_location('phrase_training_helpers',SOURCE/'train.py');helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
from model import PhraseTransformer,pack
from prepare import read,save,sha

def masked(sequence,p,rng):
 s=np.asarray(sequence);keep=rng.random(len(s))>=p
 if not keep.any():keep[rng.integers(len(s))]=True
 return s[keep]

def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 parent=read(a.parent/'training-freeze.json');cfg=parent['config'];arch=parent['arch'];initial=a.parent/'checkpoints/refine-1.0-1000.safetensors';auxpath=a.parent/'checkpoints/refine-1.0-1000-aux.safetensors'
 assert sha(initial)=='9e18e8e264775b777da22dbcf705dd356d87e3e98fd0c66adefb76b72fc77b1e'
 freeze=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),rates=[.1,.25],steps=1200,average_steps=[600,900,1200],seed=20270101,learning_rate=.00005,arch=arch,initial_sha256=sha(initial),aux_sha256=sha(auxpath),parent_freeze_sha256=sha(a.parent/'training-freeze.json'),minimum_correct={'imdb':2873,'sst':702},source_sha256=sha(Path(__file__)),plan_sha256=sha(Path(__file__).with_name('PLAN.md')),parent_sources={name:sha(SOURCE/name) for name in ('model.py','train.py','tokenizer.py')},test_accessed=False)
 save(a.out/'freeze.json',freeze)
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False);assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.30)
 c=helpers.Corpus(a.parent/'data');target=torch.tensor(c.aux,device='cuda');start=time.monotonic();candidates=[]
 for rate in freeze['rates']:
  name=f'drop-{rate}';folder=a.out/name;folder.mkdir();torch.manual_seed(freeze['seed'])
  model=PhraseTransformer(**arch).cuda();model.load_state_dict(load_file(str(initial)));aux=nn.Linear(arch['embedding'],4).cuda();aux.load_state_dict(load_file(str(auxpath)))
  opt=torch.optim.AdamW(list(model.parameters())+list(aux.parameters()),lr=freeze['learning_rate'],weight_decay=.001)
  pools=helpers.Pools({k:c.info['groups'][k] for k in cfg['logical_batch']},freeze['seed']);rng=np.random.default_rng(freeze['seed']+1);auxrng=np.random.default_rng(freeze['seed']+2)
  history=[];loss_sum=0.;tic=time.monotonic()
  for step in range(1200):
   if time.monotonic()-start>2700:raise TimeoutError('45-minute continuation ceiling reached')
   model.train();torch.manual_seed(freeze['seed']+step+1);indices=[]
   for group,count in cfg['logical_batch'].items():indices.extend(pools.take(group,count))
   opt.zero_grad(set_to_none=True)
   for ix in helpers.batches(c,indices,16384):
    full=[c.seq(i) for i in ix];cut=[masked(s,rate,rng) for s in full]
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
     z=model(pack(full,'cuda')).float();zm=model(pack(cut,'cuda')).float()
     t=torch.as_tensor(np.clip(c.teacher[ix],-8,8),device='cuda');y=torch.as_tensor(c.y[ix],dtype=torch.float32,device='cuda');label=torch.where(y>=0,y,torch.sigmoid(t))
     ce=.5*(F.binary_cross_entropy_with_logits(z,label,reduction='none')+F.binary_cross_entropy_with_logits(zm,label,reduction='none'))
     loss=(ce+.5*(z-t)**2+.1*(zm-z.detach())**2).sum()/64
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();loss_sum+=float(loss.detach())
   ids=torch.as_tensor(auxrng.integers(0,len(c.aux),512),device='cuda');extra=.02*F.mse_loss(aux(model.words(ids+1)),target[ids]);extra.backward()
   torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(aux.parameters()),1.,error_if_nonfinite=True);opt.step()
   if (step+1)%100==0:print('ROBUSTNESS',json.dumps(dict(arm=name,step=step+1,loss=loss_sum/(step+1),seconds=time.monotonic()-tic)),flush=True)
   if step+1 in freeze['average_steps']:
    file=folder/f'step-{step+1}.safetensors';helpers.weights(model,file);history.append(dict(step=step+1,file=str(file),sha256=sha(file)));save(folder/'history.json',history)
  summed={}
  for entry in history:
   assert sha(Path(entry['file']))==entry['sha256']
   state=load_file(entry['file'])
   for k,v in state.items():
    if k not in summed:summed[k]=v.double()
    else:summed[k].add_(v.double())
  mean={k:(v/len(history)).float() for k,v in summed.items()};file=a.out/(name+'-averaged.safetensors');save_file(mean,str(file));model.load_state_dict(mean)
  metrics=helpers.evaluate(model,c,'cuda',16384,a.out,name)
  result=dict(name=name,rate=rate,file=str(file),weights_sha256=sha(file),validation=metrics,passes_gate=all(metrics[d]['correct']>=freeze['minimum_correct'][d] for d in ('imdb','sst')),seconds=time.monotonic()-tic)
  candidates.append(result);save(a.out/'results.json',dict(candidates=candidates,test_accessed=False));print('CANDIDATE',json.dumps(result),flush=True)
  del model,opt,aux,summed,mean,state
 eligible=[r for r in candidates if r['passes_gate']]
 if eligible:
  tv=c.info['teacher_validation'];best=min(eligible,key=lambda r:(-min(r['validation'][d]['accuracy']-tv[d]['accuracy'] for d in ('imdb','sst')),-r['validation']['mean_accuracy'],r['validation']['mean_loss'],r['rate']))
  save(a.out/'nomination.json',dict(selected=best,freeze_sha256=sha(a.out/'freeze.json'),selected_before_test=True));save(a.out/'training-complete.json',dict(status='nominated',seconds=time.monotonic()-start));print('NOMINATED',json.dumps(best),flush=True)
 else:save(a.out/'complete.json',dict(status='validation_gate_failed',test_accessed=False,seconds=time.monotonic()-start));print('STOP: neither robustness candidate clears both gates',flush=True)
if __name__=='__main__':main()

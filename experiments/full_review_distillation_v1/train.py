"""Two matched full-review students, progressive unlabeled pool, resumable GPU training."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,math,time,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from model import ARCH,ReviewTransformer,pack
from data import read,save,sha

SEED=20261229

def atomic_checkpoint(path,state):
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)

class Corpus:
    def __init__(self,root):
        self.root=root;self.info=read(root/'audit.json')
        for name,h in read(root/'ready.json')['files'].items():
            if sha(root/name)!=h:raise ValueError('Dataset changed: '+name)
        self.tokens=np.load(root/'tokens.npy',mmap_mode='r');self.offsets=np.load(root/'offsets.npy',mmap_mode='r')
        self.y=np.load(root/'labels.npy');self.target=np.load(root/'targets.npy');self.chunks=np.maximum(1,(np.diff(self.offsets)+125)//126)
    def sequence(self,i):return self.tokens[self.offsets[i]:self.offsets[i+1]]

def plans(c,budget):
    nf=c.info['gold_fit'];pool=c.info['pool'];rng=np.random.default_rng(SEED);replay=np.arange(nf+pool);mismatch=0
    groups={}
    for label in (0,1):
        for count in np.unique(c.chunks[:nf]):
            ids=np.flatnonzero((c.y[:nf]==label)&(c.chunks[:nf]==count))
            if len(ids):groups[label,int(count)]=ids
    for i in range(nf,nf+pool):
        label=int(c.target[i]>=.5);count=int(c.chunks[i]);options=[k[1] for k in groups if k[0]==label];nearest=min(options,key=lambda x:(abs(x-count),x));mismatch+=nearest!=count
        replay[i]=int(rng.choice(groups[label,nearest]))
    cost=np.maximum(c.chunks[:nf+pool],c.chunks[replay]);allplans=[]
    for phase,n in enumerate((min(5000,pool),min(20000,pool),pool)):
        for repeat in range(2):
            epoch=phase*2+repeat;gen=np.random.default_rng(SEED+epoch);order=gen.permutation(nf+n);batches=[]
            for off in range(0,len(order),512):
                block=sorted(order[off:off+512].tolist(),key=lambda i:int(cost[i]));batch=[];used=0
                for i in block:
                    if batch and (used+cost[i]>budget or len(batch)>=64):batches.append(batch);batch=[];used=0
                    batch.append(i);used+=int(cost[i])
                if batch:batches.append(batch)
            gen.shuffle(batches);assert sorted(i for b in batches for i in b)==list(range(nf+n))
            allplans.append(dict(epoch=epoch,pool=n,batches=batches))
    return replay,allplans,dict(replay_length_mismatches=mismatch,max_single_review_chunks=int(cost.max()),steps=sum(len(p['batches']) for p in allplans),phases=[dict(epoch=p['epoch']+1,pool=p['pool'],steps=len(p['batches'])) for p in allplans])

def batches_for_eval(c,indices,budget):
    batch=[];used=0
    for i in indices:
        if batch and (used+c.chunks[i]>budget or len(batch)>=64):yield batch;batch=[];used=0
        batch.append(int(i));used+=int(c.chunks[i])
    if batch:yield batch

@torch.inference_mode()
def evaluate(model,c,indices,device,budget):
    model.eval();values=[]
    for batch in batches_for_eval(c,indices,budget):
        z=model(*pack([c.sequence(i) for i in batch],device)).float();values.extend(z.cpu().tolist())
    z=np.asarray(values,dtype='f8');y=c.y[indices].astype('f8');assert np.isfinite(z).all()
    return dict(n=len(y),correct=int(((z>0)==y).sum()),accuracy=float(((z>0)==y).mean()),loss=float(np.mean(np.logaddexp(0,z)-y*z))),z

def main(w,wall_hours):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    device='cuda' if torch.cuda.is_available() else 'cpu';hardware=read(w/'hardware.json')
    if device!=hardware['device']:raise RuntimeError('Hardware changed since benchmark')
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
    c=Corpus(w/'dataset');budget=hardware['chosen_chunk_budget'];replay,plan,planinfo=plans(c,budget)
    planhash=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    source=Path(__file__).parent;freeze=dict(seed=SEED,arch=ARCH,chunk_budget=budget,plan_sha256=planhash,plan=planinfo,dataset_ready_sha256=sha(w/'dataset/ready.json'),hardware_sha256=sha(w/'hardware.json'),
        sources={p.name:sha(p) for p in source.glob('*.py')},learning_rate=.0015,weight_decay=.01,pseudo_slot_weight=.5,epochs=6,stages=[5000,20000,c.info['pool']],
        arms=['gold_replay','distilled'],selection='highest validation accuracy, then lower loss, then earlier epoch',full_reviews=True,test_labels_loaded=False,
        note='Progressive curriculum; phases confound larger pool with more training, but within-phase control has matched batch slots and optimizer updates.')
    if (w/'training-freeze.json').exists():
        if read(w/'training-freeze.json')!=freeze:raise RuntimeError('Frozen training configuration changed')
    else:save(w/'training-freeze.json',freeze)
    out=w/'runs';out.mkdir(exist_ok=True);nf=c.info['gold_fit'];dev=list(range(*c.info['split']['dev']));total_steps=planinfo['steps'];start=time.monotonic()
    print('TRAINING PLAN',json.dumps(planinfo),'device',device,flush=True)
    for epoch in range(6):
        for arm in ('gold_replay','distilled'):
            folder=out/arm;folder.mkdir(exist_ok=True);checkpoint=folder/'resume.pt'
            torch.manual_seed(SEED);model=ReviewTransformer(**ARCH).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
            hist=[];step=0;next_epoch=0;batch_start=0
            if checkpoint.exists():
                state=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);hist=state['history'];step=state['step'];next_epoch=state['epoch'];batch_start=state['batch'];del state
            if next_epoch>epoch:del model,opt;continue
            if next_epoch!=epoch:raise RuntimeError('Nonsequential checkpoint')
            batches=plan[epoch]['batches'];model.train();loss_sum=0.;seen=0;tic=time.monotonic();last=tic
            def commit(ep,b):
                atomic_checkpoint(checkpoint,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=hist,step=step,epoch=ep,batch=b))
            for j in range(batch_start,len(batches)):
                if time.monotonic()-start>wall_hours*3600:commit(epoch,j);raise RuntimeError('Wall-time ceiling reached; checkpoint saved for explicit continuation')
                slots=batches[j];ix=[int(replay[i]) for i in slots] if arm=='gold_replay' else slots
                target=c.y[ix].astype('f4') if arm=='gold_replay' else c.target[ix]
                weights=np.array([1. if i<nf else .5 for i in slots],dtype='f4')
                torch.manual_seed(SEED+step+1);warm=max(1,int(.05*total_steps));factor=(step+1)/warm if step<warm else .1+.45*(1+math.cos(math.pi*(step-warm)/max(1,total_steps-warm)))
                opt.param_groups[0]['lr']=.0015*factor;opt.zero_grad(set_to_none=True)
                batch=pack([c.sequence(i) for i in ix],device)
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    logits=model(*batch).float();t=torch.as_tensor(target,device=device);v=torch.as_tensor(weights,device=device)
                    loss=(F.binary_cross_entropy_with_logits(logits,t,reduction='none')*v).sum()/v.sum()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();step+=1
                loss_sum+=float(loss.detach())*len(ix);seen+=len(ix)
                if (j+1)%100==0:commit(epoch,j+1)
                if time.monotonic()-last>=45:
                    print(json.dumps(dict(arm=arm,epoch=epoch+1,batch=j+1,batches=len(batches),global_step=step,loss=loss_sum/max(1,seen),elapsed_seconds=time.monotonic()-tic)),flush=True);last=time.monotonic()
            metric,pred=evaluate(model,c,dev,device,budget);record=dict(epoch=epoch+1,pool=plan[epoch]['pool'],step=step,validation=metric,epoch_seconds=time.monotonic()-tic,partial_train_loss=loss_sum/max(1,seen))
            path=folder/f'epoch-{epoch+1}.safetensors';save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(path));np.save(folder/f'epoch-{epoch+1}-dev.npy',pred)
            record['weights_sha256']=sha(path);hist.append(record);save(folder/'history.json',hist);commit(epoch+1,0)
            print('EPOCH COMPLETE',arm,json.dumps(record),flush=True);del model,opt
            if device=='cuda':torch.cuda.empty_cache()
    nominees={}
    for arm in ('gold_replay','distilled'):
        history=read(out/arm/'history.json');best=min(history,key=lambda r:(-r['validation']['accuracy'],r['validation']['loss'],r['epoch']))
        nominees[arm]=dict(best=best,file=str((out/arm/f"epoch-{best['epoch']}.safetensors").relative_to(w)))
    save(w/'nomination.json',dict(training_freeze_sha256=sha(w/'training-freeze.json'),models=nominees,selected_before_test=True));print('TRAINING COMPLETE; nominees frozen before test.',json.dumps(nominees),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--wall-hours',type=float,default=12);a=p.parse_args();main(a.work,a.wall_hours)

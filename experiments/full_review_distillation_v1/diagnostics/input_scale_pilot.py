"""Training-only scale diagnostic; no development/test rows or published accuracy claim."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import model as net
from train import Corpus,evaluate

def main(work):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);torch.cuda.set_per_process_memory_fraction(.30)
    c=Corpus(work/'dataset');nf=c.info['gold_fit'];rng=np.random.default_rng(20261230)
    ix=np.r_[rng.choice(np.flatnonzero(c.y[:nf]==0),1024,replace=False),rng.choice(np.flatnonzero(c.y[:nf]==1),1024,replace=False)];original=net.positions;results={}
    for scale in (1.,.05):
        net.positions=lambda n,w,device,dtype,s=scale:original(n,w,device,dtype)*s
        torch.manual_seed(20261229);m=net.ReviewTransformer(**net.ARCH).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.01);curve=[];step=0
        for epoch in range(4):
            order=np.random.default_rng(20261230+epoch).permutation(ix);batches=[]
            for off in range(0,len(order),128):
                ids=sorted(order[off:off+128].tolist(),key=lambda i:c.chunks[i]);batch=[];cost=0
                for i in ids:
                    if batch and cost+c.chunks[i]>64:batches.append(batch);batch=[];cost=0
                    batch.append(i);cost+=c.chunks[i]
                if batch:batches.append(batch)
            np.random.default_rng(20261230+epoch).shuffle(batches);m.train();loss_sum=0
            for b in batches:
                torch.manual_seed(20261229+step+1);opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.0015*min(1.,(step+1)/20)
                with torch.autocast('cuda',dtype=torch.bfloat16):z=m(*net.pack([c.sequence(i) for i in b],'cuda')).float();loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor(c.y[b].astype('f4'),device='cuda'))
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();step+=1;loss_sum+=float(loss)*len(b)
            metric,_=evaluate(m,c,ix.tolist(),'cuda',64);row=dict(epoch=epoch+1,training_fit=metric,online_loss=loss_sum/len(ix));curve.append(row);print('SCALE',scale,json.dumps(row),flush=True)
        results[str(scale)]=curve;del m,opt;torch.cuda.empty_cache()
    net.positions=original
    (work/'diagnostics/input-scale-pilot.json').write_text(json.dumps(dict(scope='2048 gold training reviews only; same-input optimization diagnostic, not held-out accuracy',indices=ix.tolist(),results=results),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);main(p.parse_args().work)

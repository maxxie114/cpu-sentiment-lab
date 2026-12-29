"""Training-only diagnostic after v1 collapsed; no validation/test selection."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import model as net
from train import Corpus

def main(work):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);torch.cuda.set_per_process_memory_fraction(.30)
    c=Corpus(work/'dataset');nf=c.info['gold_fit'];ix=np.r_[np.flatnonzero(c.y[:nf]==0)[:8],np.flatnonzero(c.y[:nf]==1)[:8]]
    batch=net.pack([c.sequence(int(i)) for i in ix],'cuda');target=torch.tensor(c.y[ix].astype('f4'),device='cuda');original_position=net.positions;result={}
    for name,amp,scale,lr in [('original_bf16',True,1.,.0015),('original_fp32',False,1.,.0015),('small_positions_bf16',True,.05,.0015),('lower_lr_bf16',True,1.,.0003)]:
        net.positions=lambda n,w,dev,dtype,s=scale:original_position(n,w,dev,dtype)*s
        torch.manual_seed(20261229);m=net.ReviewTransformer(**net.ARCH).cuda();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);curve=[];started=time.monotonic()
        for step in range(201):
            m.train();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):z=m(*batch).float();loss=torch.nn.functional.binary_cross_entropy_with_logits(z,target)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if step in (0,25,50,100,200):
                m.eval()
                with torch.no_grad():z=m(*batch);acc=float(((z>0)==target).float().mean());std=float(z.std())
                row=dict(step=step,loss=float(loss),accuracy=acc,logit_std=std);curve.append(row);print(name,json.dumps(row),flush=True)
        result[name]=dict(curve=curve,seconds=time.monotonic()-started,position_scale=scale,lr=lr,amp=amp)
        del m,opt;torch.cuda.empty_cache()
    net.positions=original_position
    out=work/'diagnostics';out.mkdir(exist_ok=True);(out/'real-batch-learning.json').write_text(json.dumps(dict(scope='16 gold TRAIN reviews only; deliberately overfit diagnostic, not generalization',indices=ix.tolist(),results=result),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);main(p.parse_args().work)

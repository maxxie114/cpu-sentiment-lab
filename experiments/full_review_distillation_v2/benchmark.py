"""Synthetic hardware admission, not a sentiment experiment or evaluation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,json,time
from pathlib import Path
import torch
from model import ReviewTransformer,ARCH,pack

def main(work):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(20261229)
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
    m=ReviewTransformer(**ARCH).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.0015)
    seq=list(range(104,104+504));results=[]
    for chunks in (16,32,64):
        batch=pack([seq]*(chunks//4),device);y=torch.zeros(chunks//4,device=device)
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        times=[]
        for j in range(4):
            start=time.monotonic();opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                z=m(*batch);loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if device=='cuda':torch.cuda.synchronize()
            if j:times.append(time.monotonic()-start)
        seconds=sum(times)/len(times);row=dict(chunks=chunks,seconds=seconds,content_tokens_per_second=(chunks//4)*len(seq)/seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None);results.append(row);print(row,flush=True)
    eligible=[r for r in results if device!='cuda' or r['peak_allocated_bytes']<1_200_000_000]
    chosen=max(eligible,key=lambda r:r['content_tokens_per_second'])
    report=dict(device=device,torch=torch.__version__,cuda_build=torch.version.cuda,gpu=torch.cuda.get_device_name() if device=='cuda' else None,parameters=sum(p.numel() for p in m.parameters()),arch=ARCH,chosen_chunk_budget=chosen['chunks'],measurements=results,synthetic_only=True)
    path=work/'hardware.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);main(p.parse_args().work)

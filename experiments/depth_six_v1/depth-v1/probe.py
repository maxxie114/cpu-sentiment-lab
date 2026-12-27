"""Timing only: replay batch sizes from training lengths; no actual words, labels or teacher scores."""
import argparse, gc, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import engine as e
import frozen_cache as fc
from frozen_cache import check,sha256,read,digest
from cpu_sentiment.util import rss_mb
from depth_engine import DepthEngine

LOCK='7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920'


def widths(run,cache):
    check(sha256(run/'protocol.json')==LOCK,'parent protocol')
    spec=read(run/'protocol.json');p=cache/'base'
    check(sha256(cache/'manifest.json')==spec['cache_manifest'] and
          sha256(p/'record.json')==read(cache/'manifest.json')['base'],'cache provenance')
    def arr(k):
        f=p/(k+'.npy');check(sha256(f)==read(p/'record.json')['arrays'][k],'metadata');return np.load(f,allow_pickle=False)
    lens=arr('lengths');sources=arr('source_ix');roots=arr('root_ix')
    check(len(lens)==74749 and np.array_equal(lens[66215:],lens[sources]),'length pairs')
    dummy=SimpleNamespace(seq=[range(int(x)) for x in lens],roots=roots.tolist(),gold=np.zeros(66215,dtype=np.uint8))
    widths=[[],[]]
    for s in (503,509,521):
        plan=e.plan(dummy,s,spec['per_pass'][str(s)]);check(digest(plan)==spec['plans'][str(s)],'batch plans')
        for main,aux in plan:
            widths[int(not aux)].append(int(lens[main+sources[aux].tolist()].max()))
    return widths


def quantile_sample(lst,n):
    values=sorted(lst)
    return [values[(2*i+1)*len(values)//(2*n)] for i in range(n)]


class Synthetic:
    def __init__(self,cfg):
        self.g=torch.Generator().manual_seed(9831);self.seq=[];self.cfg=cfg
        self.types=torch.randn(30522,256,generator=self.g,dtype=torch.float16)
        self.gold=np.arange(96,dtype=np.uint8)%2
    def prepare(self,w):
        self.ids=torch.randint(104,30522,(108,w),generator=self.g)
        self.ids[:,0]=101;self.ids[:,-1]=102;self.mask=torch.ones_like(self.ids,dtype=torch.bool)
        self.seq=self.ids[:96].tolist();self.t=torch.randn(108,2,generator=self.g)
        self.z=torch.randn(108,w,2,96,dtype=torch.float16,generator=self.g)
    def expand(self,main,aux,arm):
        return self.ids,self.mask,torch.tensor(self.gold,dtype=torch.long),self.t,self.z


def benchmark(cfg,depth,widths):
    data=Synthetic(cfg);m=e.Engine(cfg,e.Layout(),503,'replay');base=m.start
    if depth!=3:
        del m;m=DepthEngine(cfg,e.Layout(),503,depth,base)
    main=list(range(96));aux=list(range(12));sampled=[];timings=[];wall=time.monotonic();cpu=time.process_time()
    for phase,(n,lst) in enumerate(zip((48,12),widths)):
        if phase:m.step=m.layout.expanded
        ix=(main,[] if phase else aux)
        use=quantile_sample(lst,n);sampled.append(use)
        # Warmup includes a 64-token stress case, not a measured training time.
        for w in (64,24,24):data.prepare(w);m.update(data,ix)
        ts=[]
        for w in use:
            data.prepare(w);start=time.monotonic();m.update(data,ix);ts.append(time.monotonic()-start)
        timings.append(ts)
    per=[sum(t)/len(t) for t in timings];estimated=sum(a*b for a,b in zip(per,(4830,252)))
    return dict(depth=depth,params=sum(p.numel() for p in m.student.parameters()),
        blocks=sum(p.numel() for p in m.student.layers.parameters()),sample_widths=sampled,seconds=timings,
        mean_expanded_s=per[0],mean_roots_s=per[1],projected_per_seed_s=estimated,peak_process_mib=rss_mb(),
        total_wall_s=time.monotonic()-wall,process_cpu_s=time.process_time()-cpu)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','run','cache','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();fc.cpu(2);w=widths(a.run,a.cache);spec=read(a.run/'protocol.json')
    check(sha256(a.config)==spec['config'] and fc.runtime()==spec['runtime'],'CPU config')
    cfg=read(a.config);result={}
    for depth in (3,4,6):
        rec=benchmark(cfg,depth,w);result[str(depth)]=rec;print('depth',depth,'step proxy seconds per seed',rec['projected_per_seed_s'],'process peak MiB',rec['peak_process_mib'],flush=True);gc.collect()
    # Select the largest eligible treatment before any fit or outcome.
    eligible=[d for d in (6,4) if result[str(d)]['projected_per_seed_s']*1.20+45<=2400 and result[str(d)]['peak_process_mib']<=2800]
    payload=dict(probes=result,chosen_depth=eligible[0] if eligible else None,mean_widths=[sum(x)/len(x) for x in w],
                 program_seconds_ceiling=7200,per_seed_ceiling=2400,threads=2,protocol=LOCK,
                 scope='Synthetic tokens, labels and targets. Timed kernel proxy, not a fit or an accuracy result. Shared cumulative peaks.')
    fc.save_new(a.out,fc.encoded(payload));print('chosen depth',payload['chosen_depth'])

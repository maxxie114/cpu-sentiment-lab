"""Synthetic timing of lexical priming and clean replay with the previous shape quantiles.

No actual model checkpoint, training words, gold labels, teacher data or split.
"""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
import engine as e
import frozen_cache as fc
from frozen_cache import read,check,sha256,encoded,save_new
from prime_engine import PrimeEngine,PrimeLayout
from cpu_sentiment.util import rss_mb

PROBE_SHA='9ad5f2cb35ec6babdadc27d5d462ec3beb437af31359b1c9008fcef98df511db'
CONFIG_SHA='c4fd68f81261b63fddae1508b1dc8bf489c6048ee181af3fa1798377b54ecfff'


class Corpus:
    def __init__(self):
        self.g=torch.Generator().manual_seed(4312071);self.seq=[];self.gold=np.arange(96,dtype=np.uint8)%2
        self.types=torch.randn(30522,256,generator=self.g,dtype=torch.float16)

    def prepare(self,w):
        self.x=torch.randint(104,30522,(108,w),generator=self.g);self.x[:,0]=101;self.x[:,-1]=102
        self.m=torch.ones_like(self.x,dtype=torch.bool);self.y=torch.tensor(self.gold,dtype=torch.long)
        self.seq[:]=self.x[:96].tolist();self.t=torch.randn(108,2,generator=self.g)
        self.z=torch.randn(108,w,2,96,generator=self.g)

    def expand(self,main,views,arm):
        return self.x,self.m,self.y,self.t,self.z


def pilot(config,probe):
    check(sha256(config)==CONFIG_SHA and sha256(probe)==PROBE_SHA,'timing input pins')
    cfg=read(config);widths=read(probe)['probes']['3']['sample_widths']
    check([len(v) for v in widths]==[48,12],'widths')
    begin=time.monotonic();base=e.Engine(cfg,PrimeLayout(),503,'replay');start=base.start;del base
    model=PrimeEngine(cfg,PrimeLayout(),503,start);raw=Corpus();data=raw
    times=[]
    for phase,ws in enumerate(widths):
        if phase:model.step=model.layout.expanded
        batch=(list(range(96)),[] if phase else list(range(12)))
        for w in (64,24,24):
            raw.prepare(w);tic=time.monotonic();model.update(data,batch)
            if model.step==1:prime_plus_first=time.monotonic()-tic
        section=[]
        for w in ws:
            raw.prepare(w);tic=time.monotonic();model.update(data,batch);section.append(time.monotonic()-tic)
        times.append(section)
    mean=[sum(a)/len(a) for a in times];projected=4830*mean[0]+252*mean[1]+prime_plus_first
    longest=max(690*mean[0]+prime_plus_first,252*mean[1])
    return dict(shape_source=PROBE_SHA,config=CONFIG_SHA,used_widths=widths,prime_plus_first_s=prime_plus_first,longest_projected_segment_s=longest,seconds=times,phase_step_s=mean,
                ceiling_s=1500,projected_update_s=projected,screen_pass=projected*1.1+50<=1500 and rss_mb()<=2500 and longest*1.2+10<=270,
                wall_including_warmup_s=time.monotonic()-begin,peak_mib=rss_mb(),threads=2,
                note='Synthetic timing only. Software overhead and real input gathering not included in projected update time.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['config','probe','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();fc.cpu(2);fc.runtime();obj=pilot(a.config,a.probe);save_new(a.out,encoded(obj))
    print('projection s',obj['projected_update_s'],'peak MiB',obj['peak_mib'],'eligible',obj['screen_pass'])

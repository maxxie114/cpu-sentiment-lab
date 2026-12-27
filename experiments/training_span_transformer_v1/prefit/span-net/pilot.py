"""Timing-only. Use genuine lengths and fresh random token IDs, random labels and throw-away weights."""
import time,argparse,math,hashlib
from pathlib import Path
import torch,numpy as np
import net_core as c
from frozen_cache import check,encoded,save_new
from cpu_sentiment.util import rss_mb

def pilot(cache):
    parts,_,_=c.roster(cache);timings=[];proof=[];plans=[]
    for k,p in enumerate(parts):
        proof.append(p['proof']);n=len(p['labels']);b=c.batches(p['lengths'],k,c.SEEDS[0],0);widths=sorted(max(p['lengths'][i] for i in row) for row in b);plans.append((len(widths),widths))
    widths=sorted(w for n,seq in plans for w in seq);sample=[widths[int((j+.5)*len(widths)/48)] for j in range(48)]
    m,opt=c.construct(71071);init=c.weights(m.state_dict());g=np.random.default_rng(33);total=4*max(n for n,v in plans)
    for j,width in enumerate([64,15,15]+sample):
        ids=g.integers(104,30522,size=(c.BATCH,width));ids[:,0]=101;ids[:,-1]=102;x=ids.tolist();y=g.integers(0,2,size=c.BATCH).tolist()
        t=time.monotonic();c.step(m,opt,x,y,j,total)
        if j>=3:timings.append(time.monotonic()-t)
    params=sum(x.numel() for x in m.parameters());per=sum(timings)/len(timings);projection=total*per;payload=params*12+500000;disk=payload*40+payload*16+1_000_000_000
    return dict(folds=proof,arch=c.ARCH,parameters=params,widths=sample,seconds=timings,mean_step_s=per,max_steps=total,arm_projection_s=projection,all_projection_s=per*c.EPOCHS*len(c.SEEDS)*len(c.POLICIES)*sum(k for k,_ in plans),
       peak_mib=rss_mb(),checkpoint_bytes=payload,required_bytes=disk,synthetic_start=init,synthetic_end=c.weights(m.state_dict()),
       note='No real fit. 48 representative shape probes plus 3 excluded warmups; two CPU threads. No data preparation, state I/O or evaluation in projection.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();c.fc.cpu(2);c.fc.runtime();r=pilot(a.cache);save_new(a.out,encoded(r));print({k:v for k,v in r.items() if k not in ('seconds','folds','widths')});print('fit sizes, matched swaps',[(z['methods']['matched_block']['n'],z['matched']) for z in r['folds']])

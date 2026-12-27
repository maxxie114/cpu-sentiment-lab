"""Synthetic update timing, precise memory and state sizing. No teacher fit or model scores."""
from pathlib import Path
import argparse,math,time,io
import numpy as np,torch
import transfer as t
import fw as prev
from fw import fc,c,st,read,sha256,check,save_new,encoded
from cpu_sentiment.util import rss_mb

def guard(usage):
    a=usage;v=math.fsum(a['seconds'])/len(a['seconds'])*1188
    check(len(a['seconds'])==len(a['widths'])==64 and min(a['seconds'])>0 and math.isclose(v,a['projected_s']) and v*1.5+12<=st.CAP and v*.75+10<=st.WINDOW,'timing margin');check(a['state_bytes']<13500000 and a['peak_mib']<1200,'resources')

def run(cache,previous):
    old=prev.previous(previous);s=old['protocol'];prior=read(c.prior.pin(c.prior.HERE/'aggregate.json',s['prior']));prev.compatible(s,prior);fit,stats,_=t.inputs(cache,s,prior);check(stats==read(Path(__file__).resolve().parent/'structure.json'),'unchanged grouping')
    widths=sorted(max(fit['lens'][i] for i in b) for seed in (601,607) for e in range(4) for b in c.batches(fit['lens'],0,seed,e));sample=[widths[int(len(widths)*(i+.5)/64)] for i in range(64)];m,opt=c.construct(78931);rng=np.random.default_rng(6541);times=[];n=0
    for j,w in enumerate([64,20,15]+sample):
        x=rng.integers(104,30522,size=(192,w));x[:,0]=101;x[:,-1]=102;seq=x.tolist();y=rng.integers(0,2,size=192).tolist();u=rng.random(192,dtype=np.float32);tic=time.monotonic();r,z,_=t.step(m,opt,seq,y,u,j,1188);n+=1
        if j>=3:times.append(time.monotonic()-tic)
    fh=io.BytesIO();torch.save(dict(binding='z'*64,step=1188,model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),trace=[f'{i:064x}' for i in range(1188)],stats=[list(z) for _ in range(1188)]),fh);size=fh.tell();fh.close()
    record=dict(seconds=times,widths=sample,state_bytes=size,peak_mib=rss_mb(),projected_s=math.fsum(times)/64*1188,scope='Synthetic steps and timing only. Actual fit lengths determine representative batch shapes.');guard(record);return record
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['cache','previous','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();fc.cpu(2);check(not a.out.exists(),'output');r=run(a.cache,a.previous);save_new(a.out,encoded(r));print({k:v for k,v in r.items() if k not in ['seconds','widths']})

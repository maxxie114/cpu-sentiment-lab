"""Timing-only draw with artificial IDs and labels; no genuine training step."""
from pathlib import Path
import argparse,time,io,math
import numpy as np,torch
import basis,fw as prev
from fw import c,fc,check,save_new,encoded
from cpu_sentiment.util import rss_mb

def inputs(a):
    s=prev.previous(a.previous)['protocol'];prior=c.prior.read(c.prior.pin(c.prior.HERE/'aggregate.json',s['prior']));prev.compatible(s,prior);rows=c.prior.load(a.cache)
    p=c.make_fold(*rows,0,prior['folds'][0]);check(p['proof']==s['folds'][0],'exact fold');q=p['query'];roots,ry,_,words,_=rows;ix=p['pair']['matched_block'];n=len(roots)
    check(set(q).isdisjoint(ix),'fit exclusion');x=[[101,*(roots[i] if i<n else words[i-n]),102] for i in ix];return dict(x=x,ids=ix,lens=p['lengths'],y=p['labels']), (q,([[101,*roots[i],102] for i in q],[int(ry[i]) for i in q]))

def run(a):
    fit,_=inputs(a);views,proof=basis.load(a.teacher,a.vocab,fit);widths=[]
    for s in (601,607):
        for e in range(4):widths.extend(max(fit['lens'][i] for i in row) for row in c.batches(fit['lens'],0,s,e))
    widths.sort();sample=[widths[int((j+.5)*len(widths)/64)] for j in range(64)];m,opt,ini=basis.start(11891,views['aligned']);g=np.random.default_rng(71234);elapsed=[];trace=[];stats=[]
    params=sum(t.numel() for t in m.parameters());start,pr=basis.fold(m);check(pr['folded']==ini and pr['update_l2']==0,'pristine');del start
    for j,w in enumerate([64,12,15]+sample):
        ids=g.integers(104,30522,size=(192,w));ids[:,0]=101;ids[:,-1]=102;x=ids.tolist();y=g.integers(0,2,size=192).tolist();t=time.monotonic();r,z=c.step(m,opt,x,y,j,1188);elapsed.append(time.monotonic()-t);trace.append(r);stats.append(z)
    # Distinct worst-length trace metadata; estimates include a complete optimizer and the RNG.
    fh=io.BytesIO();torch.save(dict(step=1188,binding='0'*64,model=m.state_dict(),opt=opt.state_dict(),trace=[f'{i:064x}' for i in range(1188)],stats=[list(stats[i%len(stats)]) for i in range(1188)],rng=torch.get_rng_state()),fh);size=fh.tell();fh.close()
    merged,desc=basis.fold(m);p=c.Student(**c.ARCH);p.load_state_dict(merged,strict=True);m.eval();p.eval();ids,mask=c.batchize(x)
    with torch.no_grad():gap=float((p(ids,mask)-m(ids,mask)).abs().max())
    check(gap<1e-4 and pr['parameters']==1062786 and params==1087362,'reconstruction')
    measured=elapsed[3:];per=math.fsum(measured)/len(measured);return dict(timed_widths=sample,measured=measured,parameters=params,checkpoint_projection=size,arm_seconds=1188*per,total_seconds=4752*per,peak_mib=rss_mb(),basis=proof,synthetic_merge_error=desc['max_abs_error'],synthetic_logit_error=gap,initial_equal=True,scope='Only synthetic updates, genuine fit lengths for workload estimation. No genuine query or fit scores.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('teacher','vocab','cache','previous','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();fc.cpu(2);check(not a.out.exists(),'prior pilot');r=run(a);save_new(a.out,encoded(r));print({k:v for k,v in r.items() if k not in ('measured','timed_widths')})

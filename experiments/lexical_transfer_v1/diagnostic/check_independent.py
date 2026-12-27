"""Second route: final safetensors, NumPy float64, independent base counts and graph."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

PIN='52726e3baf957d58324a7055b96680f3bee30d004b21d646f3bb5be2fc29a128'
def need(b,why):
    if not b:raise ValueError(why)

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(x):return x/np.sqrt(np.einsum('ij,ij->i',x,x)[:,None])
def run(a):
    need(h(a.report)==PIN,'report');r=json.loads(a.report.read_bytes());cache=a.cache/'base';meta=cache/'record.json'
    need(h(meta)=='7f42e5ba09af1877d9ae416a915542aeec373219954807e3a276d31398d4023d','base');arr={}
    for key in ('tokens','gold','types'):
        f=cache/(key+'.npy');need(h(f)==json.loads(meta.read_bytes())['arrays'][key],'array');arr[key]=np.load(f,allow_pickle=False)
    count=np.zeros(30522,dtype=np.int64);targets=arr['types'].astype('float64');anchors={}
    for row,y in zip(arr['tokens'],arr['gold']):
        z=[int(x) for x in row if x>=104]
        for w in z:count[w]+=1
        if len(z)==1:need(anchors.setdefault(z[0],int(y))==y,'collision')
    keys=sorted(anchors);lab=np.array([anchors[k] for k in keys]);u=unit(targets[keys]);dist=np.linalg.norm(u,axis=1)**2
    d=dist[:,None]+dist[None,:]-2*u@u.T;np.fill_diagonal(d,np.inf);other=d.argmin(1)
    cells=np.bincount(2*lab+lab[other],minlength=4).reshape(2,2).tolist();need(cells==r['single_piece']['table'],'graph')
    errors=[];rows=0
    for name,study in [('context',a.context),('replay',a.replay)]:
        frozen=study/'freeze.json';need(h(frozen)==r['locks'][name][1],'freeze');fr=json.loads(frozen.read_bytes())
        for seed in [503,509,521]:
            tag=str(seed)+'-'+name;fp=study/'arms'/tag/'endpoint.safetensors';need(h(fp)==fr['arms'][tag]['endpoint'],'endpoint')
            w=load_file(str(fp))['tokens.weight'].astype('float64');rows+=len(w)-104
            for k,lo,hi in [('absent',0,0),('1-3',1,3),('4-100',4,100),('101+',101,10**7)]:
                sel=np.where((count>=lo)&(count<=hi)&(np.arange(len(count))>=104))[0];out=r['arms'][tag]['alignment']['5082'][k]
                need(r['inventory'][k]=={'types':len(sel),'occurrences':int(count[sel].sum())},'frequency')
                x=unit(w[sel]);y=unit(targets[sel]);c=(x*y).sum(1)
                for key,obs in [('cosine',c.mean()),('rotated',(x*np.vstack([y[-1],y[:-1]])).sum(1).mean()),('norm',np.sqrt((w[sel]**2).sum(1)).mean())]:errors.append(abs(float(obs)-out[key]))
                if lo:errors.append(abs(float(c@count[sel]/count[sel].sum())-out['by_position']))
    need(max(errors)<1e-6 and len(errors)==90,'independent endpoint reductions')
    return dict(report=PIN,neighbour_table=cells,non_special_rows=rows,endpoint_reductions=len(errors),max_abs_error=max(errors))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('report','cache','replay','context','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();obj=run(a)
    with a.out.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(obj)

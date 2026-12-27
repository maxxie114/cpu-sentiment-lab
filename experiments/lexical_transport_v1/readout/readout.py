"""Root training rows and the offline teacher vocabulary only. Never loads a dev/test or any head from a student."""
import argparse, hashlib, json, math, platform, resource, time
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,lsqr
from scipy.linalg import solve
import torch
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
DESIGN='d90957a24f05c6dcd77a29f66dc1e0549ff34d7f55680d3a1f442709b8cbd757'
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
TEACHER='7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa'
VIEWS=('leading','full','tail','rounded','permuted','counts')

def require(b,why):
    if not b:raise ValueError(why)

def sha(p):
    require(p.is_file() and p.resolve()==p.absolute(),'file')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def verify(p,key):require(sha(p)==key,'hash: '+p.name);return p

def fold(ids):
    require(len(ids)>0 and min(ids)>=104 and max(ids)<30522,'content ID')
    data=b'lexical-readout-v1:'+np.array(sorted(ids),dtype='<i4').tobytes()
    return int.from_bytes(hashlib.sha256(data).digest()[:8],'big')%5

def matrix(bags,n=30522):
    require(len(bags)>0 and all(len(a)>0 and 104<=min(a) and max(a)<n for a in bags),'content ID')
    lens=np.array([len(a) for a in bags]);v=1/np.sqrt(lens)
    return sparse.csr_matrix((np.repeat(v,lens),np.concatenate(bags),np.r_[0,np.cumsum(lens)]),shape=(len(bags),n))

def load(cache,teacher):
    verify(ROOT/'DESIGN.md',DESIGN);meta=json.loads(verify(cache/'manifest.json',MANIFEST).read_bytes());base=cache/'base';r=json.loads(verify(base/'record.json',meta['base']).read_bytes())
    def arr(n):return np.load(verify(base/(n+'.npy'),r['arrays'][n]),mmap_mode='r',allow_pickle=False)
    ix=arr('root_ix');require(len(ix)==len(set(ix))==6047 and ix.min()>=0 and ix.max()<66215,'indices');t=arr('tokens')[ix];lens=arr('lengths')[ix];y=arr('gold')[ix].astype(np.int64);require(set(y)=={0,1},'labels')
    require(t.shape==(6047,64) and np.all(t[:,0]==101) and np.all(t[np.arange(len(t)),lens-1]==102) and np.all(t[np.arange(64)>=lens[:,None]]==0),'padding')
    bags=[v[1:l-1].tolist() for v,l in zip(t,lens)];ids=np.array([fold(b) for b in bags]);require(set(ids)==set(range(5)),'folds')
    with safe_open(verify(teacher,TEACHER),framework='pt',device='cpu') as f:w=f.get_tensor('distilbert.embeddings.word_embeddings.weight').float()
    require(w.shape==(30522,768) and torch.isfinite(w).all(),'teacher vocabulary');x=w-w.mean(0);s,v=torch.linalg.eigh(x.T@x);leading=x@v[:,-256:];tail=x@v[:,:-256]
    rounded=arr('types');require(rounded.dtype==np.float16 and np.array_equal(leading.half().numpy(),rounded),'PCA target identity');perm=np.arange(len(w));perm[104:]=np.random.default_rng(20270101).permutation(perm[104:]);mat=matrix(bags)
    z={}
    for name,v in [('leading',leading.numpy()),('full',x.numpy()),('tail',tail.numpy()),('rounded',rounded),('permuted',leading.numpy()[perm])]:z[name]=mat@v.astype(np.float64)
    z['counts']=mat;return bags,ids,y,z,dict(variance_retained=float(s[-256:].double().sum()/s.double().sum()),pca_reproduced=True,rounded_sha256=r['arrays']['types'])

def ridge(x,y,other):
    require(len(y)==x.shape[0] and x.shape[1]==other.shape[1] and set(y)=={0,1},'fit')
    m=np.asarray(x.mean(axis=0)).ravel();target=2*y.astype(np.float64)-1;bias=target.mean();target-=bias
    if sparse.issparse(x):
        a=float(x.multiply(x).sum()-x.shape[0]*(m@m))/1024;require(a>0,'constant')
        op=LinearOperator(x.shape,matvec=lambda w:x@w-m@w,rmatvec=lambda v:x.T@v-m*v.sum(),dtype='f8')
        result=lsqr(op,target,damp=math.sqrt(a),atol=1e-12,btol=1e-12,iter_lim=1000);require(result[1] in (1,2),'LSQR convergence');w=result[0]
    else:
        centered=x-m;g=centered.T@centered;a=np.trace(g)/1024;require(a>0,'constant');g.flat[::len(g)+1]+=a;w=solve(g,centered.T@target,assume_a='pos')
    out=other@w+(bias-m@w);require(np.isfinite(out).all(),'prediction');return out,float(a)

def stats(s,y,b):
    require(s.shape==y.shape==b.shape and np.isfinite(s).all() and np.isfinite(b).all() and set(y)<=set([0,1]),'score')
    hit=(s>0)==y;control=(b>0)==y
    return dict(n=len(s),correct=int(hit.sum()),fixed=int((hit&~control).sum()),lost=int((control&~hit).sum()),sse=float(np.sum((s-(2*y.astype(float)-1))**2)))

def run(a):
    t0=time.monotonic();c0=time.process_time();bags,f,y,z,desc=load(a.cache,a.teacher);scores={};penalties={}
    for key in VIEWS:
        s=np.full(len(y),np.nan);l=[]
        for k in range(5):
            test=f==k;require(np.isnan(s[test]).all(),'repeat');s[test],pen=ridge(z[key][~test],y[~test],z[key][test]);l.append(pen)
        require(np.isfinite(s).all(),'coverage');scores[key]=s;penalties[key]=l
    rows={};base=scores['leading']
    for key,s in scores.items():
        total=stats(s,y,base);folds=[stats(s[f==k],y[f==k],base[f==k]) for k in range(5)]
        rows[key]=dict(total=total,folds=folds,penalty=penalties[key],agreement=total['correct']/len(y),mse=total['sse']/len(y),correlation=float(np.corrcoef(base,s)[0,1]))
    gap=rows['full']['total']['correct']-rows['leading']['total']['correct']
    return dict(name='lexical-projection-root-readout-v1',design=DESIGN,teacher=TEACHER,manifest=MANIFEST,source=sha(Path(__file__)),projection=desc,primary='full_minus_leading',difference=gap/len(y),rows=len(y),positive=int(y.sum()),fold_sizes=np.bincount(f).tolist(),groups=len({tuple(sorted(b)) for b in bags}),content_positions=sum(map(len,bags)),fold_order_hash=hashlib.sha256(f.astype('u1').tobytes()).hexdigest(),views=rows,scope='Teacher-exposed training roots only. Not a held-out, development or student result.',runtime=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,threads=torch.get_num_threads(),wall_s=time.monotonic()-t0,cpu_s=time.process_time()-c0,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','teacher','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);require(not a.out.exists(),'prior output');q=run(a)
    with a.out.open('x') as f:json.dump(q,f,allow_nan=False,indent=2,sort_keys=True);f.write('\n')
    print(sha(a.out),q['projection'],q['difference'],q['runtime']);print(q['groups'],q['fold_sizes'],q['positive'])
    for k,v in q['views'].items():print(k,v['total'],v['agreement'],v['mse'],v['correlation'],[b['correct'] for b in v['folds']])

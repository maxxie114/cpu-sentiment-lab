"""Learn one lexical direction using training roots only, then update one existing table."""
import numpy as np
from scipy import sparse,linalg
from safetensors import safe_open
import torch
from frozen_cache import check,read,sha256

MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
TEACHER='7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa'
START=104
ALPHA=.5
DIVISOR=1024


def pinned(p,h):
    check(p.absolute()==p.resolve() and p.is_file() and sha256(p)==h,'pin: '+p.name);return p


def root_design(cache):
    meta=read(pinned(cache/'manifest.json',MANIFEST));b=cache/'base';q=read(pinned(b/'record.json',meta['base']))['arrays']
    def arr(k):return np.load(pinned(b/(k+'.npy'),q[k]),allow_pickle=False,mmap_mode='r')
    ix=arr('root_ix');check(len(ix)==len(set(ix))==6047 and ix.min()>=0 and ix.max()<66215,'training indices')
    y=arr('gold')[ix].astype(np.float64)*2-1;data=arr('tokens')[ix];lens=arr('lengths')[ix].astype(int)
    check(set(y)=={-1.,1.} and (y>0).sum()==3174 and data.shape==(6047,64),'roster')
    check(np.all(data[:,0]==101) and np.all(data[np.arange(len(ix)),lens-1]==102) and np.all(data[np.arange(64)>=lens[:,None]]==0),'padding')
    length=lens-2;check((length>0).all() and length.sum()==139747,'content counts');ids=data[(np.arange(64)>0)&(np.arange(64)<=length[:,None])]
    check(ids.min()>=START and ids.max()<30522,'special token')
    design=sparse.csr_matrix((np.repeat(1/np.sqrt(length),length),ids,np.r_[0,np.cumsum(length)]),shape=(len(y),30522))
    check(np.allclose(np.asarray(design.sum(1)).ravel(),np.sqrt(length),rtol=0,atol=1e-12),'weights')
    return design,y


def teacher_views(teacher,cache):
    with safe_open(pinned(teacher,TEACHER),framework='pt',device='cpu') as f:
        raw=f.get_tensor('distilbert.embeddings.word_embeddings.weight').float()
    check(raw.shape==(30522,768) and torch.isfinite(raw).all(),'vocabulary')
    x=raw-raw.mean(0);_,v=torch.linalg.eigh(x.T@x);pca=x@v[:,-256:]
    stored=np.load(pinned(cache/'base'/'types.npy','c8d2e651fda9e3ff649b03d652d095deeb75c762be60042a6edcdd83a7c71ee2'),allow_pickle=False)
    check(np.array_equal(pca.half().numpy(),stored),'PCA projection')
    return dict(full=x.numpy(),leading=pca.numpy())


def direction(table,design,y,alternate=False):
    check(table.ndim==2 and design.shape==(len(y),len(table)) and len(y)>1 and len(table)>START and set(y)=={-1.,1.},'shape or label')
    check(np.isfinite(table).all(),'nonfinite table');w=table.astype(np.float64);center=w.mean(axis=0);w-=center
    x=design@w;x-=x.mean(axis=0);b=y.astype(np.float64)-y.mean();reg=float(np.square(x).sum()/DIVISOR);check(reg>1e-12,'constant')
    if alternate:
        u,s,v=linalg.svd(x,full_matrices=False);beta=v.T@((s/(s*s+reg))*(u.T@b))
    else:
        g=x.T@x;g.flat[::len(g)+1]+=reg;beta=linalg.solve(g,x.T@b,assume_a='pos')
    check(np.isfinite(beta).all() and np.linalg.norm(beta)>1e-8,'degenerate readout')
    return beta,w@beta,reg


def move(raw,beta,student,target,alpha=ALPHA):
    check(raw.dtype==np.float32 and raw.ndim==2 and raw.shape[0]>START and beta.shape==(raw.shape[1],) and student.shape==target.shape==(len(raw),),'axis shape')
    check(0<=alpha<=1 and all(np.isfinite(k).all() for k in (raw,beta,student,target)) and beta@beta>1e-16,'axis values')
    out=raw.copy();delta=alpha*(target[START:]-student[START:]);change=delta[:,None]*(beta/(beta@beta))[None,:]
    out[START:]=(raw[START:].astype('f8')+change).astype('f4');check(np.isfinite(out).all() and np.array_equal(raw[:START],out[:START]),'output')
    actual=out[START:].astype('f8')-raw[START:];maxerr=float(np.max(np.abs(actual@beta-delta)))
    rel=float(np.linalg.norm(actual)/np.linalg.norm(raw[START:].astype('f8')))
    check(maxerr<=1e-5 and rel<.35,'transport safety check')
    return out,dict(max_score_error=maxerr,relative_change=rel,max_row_change=float(np.linalg.norm(actual,axis=1).max()),
                    mean_row_change=float(np.linalg.norm(actual,axis=1).mean()),rows_changed=int(np.any(actual!=0,axis=1).sum()),
                    rms_desired_shift=float(np.mean(delta**2)**.5),student_beta_norm=float(np.linalg.norm(beta)))


def cross_check(raw,out,beta,teacher,student):
    # Independent SVD solution, row blocks, and projections along the unit vector, not the construction call.
    unit=beta/np.linalg.norm(beta);err=0.;check(np.array_equal(raw[:START],out[:START]),'boundary drift')
    for i in range(START,len(out),512):
        ix=slice(i,i+512);r=raw[ix].astype('f8');want=(teacher[ix]-student[ix])/(2*np.linalg.norm(beta))
        compare=r+np.outer(want,unit);err=max(err,float(np.max(np.abs(compare-out[ix]))))
    check(err<1.e-6,'SVD reconstruction');return err

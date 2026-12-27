"""Once after all four models freeze. Never rescore original parent development predictions."""
from pathlib import Path
from collections import Counter
import math,time,statistics
import numpy as np
import torch
from safetensors.torch import load_file
import fit_interaction as ft
from fit_interaction import I,fc,ev,check,pin,read,encoded,save_new,sha256,digest
import clause_metrics as cm
from cpu_sentiment.repr_model import WordPieceTransformer
from cpu_sentiment.kd_cache import load_teacher

CONTRASTS=(('true','null'),('true','parent'),('null','parent'))
DRAWS=20000;RNG=20270103;KEYS=set(I.NAMES)|{'parent'}

def pair_name(s,k):return 'parent' if k=='parent' else str(s)+'-'+k

def scores(keys,gold,entries,draws=DRAWS):
    n=len(keys);check(n==len(set(keys)) and n>0 and set(entries)==KEYS and type(draws) is int and draws>0,'inventory')
    y=ev.pa.binary(gold,n);hit={};endpoints={}
    for k,v in entries.items():
        h=hit[k]=(ev.pa.binary(v['predictions'],n)==y).astype('i8');c=int(h.sum());loss=v['cross_entropy']
        check(type(v['correct']) is int and c==v['correct'] and v['n']==n and type(loss) is float and math.isfinite(loss) and loss>=0,'metrics')
        endpoints[k]=dict(correct=c,n=n,accuracy=c/n,cross_entropy=loss)
    out={};d=[];order=sorted(range(n),key=keys.__getitem__)
    for p,q in CONTRASTS:
        z=[];dist=[]
        for s in I.SEEDS:
            l=pair_name(s,p);r=pair_name(s,q);delta=hit[l]-hit[r];dist.append(delta)
            z.append(dict(seed=s,fixed=int((delta==1).sum()),lost=int((delta==-1).sum()),delta=float(delta.mean()),ce_change=entries[l]['cross_entropy']-entries[r]['cross_entropy']))
        means=[v['delta'] for v in z];d.append(np.sum(dist,axis=0)[order]);out[p+'_minus_'+q]=dict(pairs=z,mean=statistics.mean(means),sample_sd=statistics.stdev(means),mean_ce_change=statistics.mean(x['ce_change'] for x in z))
    rng=np.random.default_rng(RNG);boot=np.zeros((draws,3));d=np.asarray(d)
    for k in range(draws):boot[k]=d[:,rng.integers(n,size=n)].sum(1)/(2*n)
    for k,v in enumerate(out.values()):v['interval']=np.quantile(boot[:,k],[.025,.975]).tolist()
    return dict(contrasts=out,endpoints=endpoints,n=n,primary='true_minus_null',draws=draws,rng=RNG)


def audit_metrics(keys,y,records,report,draws=DRAWS):
    n=len(y);check(n>0 and n==len(keys)==len(set(keys))==report['n'] and set(records)==set(report['endpoints'])==KEYS,'inventory')
    check(report['primary']=='true_minus_null' and report['draws']==draws and report['rng']==RNG and set(report['contrasts'])=={'true_minus_null','true_minus_parent','null_minus_parent'},'parameters')
    check(all(type(i) is int and i in (0,1) for i in y),'gold');errs=[];hits={}
    for name,x in records.items():
        p=x['predictions'];check(len(p)==n and all(type(t) is int and t in (0,1) for t in p),'integer predictions');h=hits[name]=[int(u==v) for u,v in zip(p,y)];loss=x['cross_entropy']
        check(x['n']==n and sum(h)==x['correct'] and report['endpoints'][name]==dict(n=n,correct=sum(h),accuracy=sum(h)/n,cross_entropy=loss),'endpoint')
        if name!='parent':
            values=x['logits'];check(len(values)==n and all(len(a)==2 and all(type(t) is float and math.isfinite(t) for t in a) for a in values),'logits')
            check(p==[int(b>a) for a,b in values],'argmax');z=[v[1-i]-v[i] for v,i in zip(values,y)]
            ce=math.fsum(max(v,0)+math.log1p(math.exp(-abs(v))) for v in z)/n;check(math.isclose(ce,loss,rel_tol=1e-6,abs_tol=1e-7),'cross-entropy');errs.append(abs(ce-loss))
    patterns={};order=sorted(range(n),key=keys.__getitem__)
    for name,c in report['contrasts'].items():
        left,right=name.split('_minus_');rows=[];means=[];costs=[];check(len(c['pairs'])==2,'pairs')
        for s,q in zip((557,563),c['pairs']):
            k=f'{s}-{left}';l='parent' if right=='parent' else f'{s}-{right}';a=[i-j for i,j in zip(hits[k],hits[l])];rows.append(a);means.append(sum(a)/n);costs.append(records[k]['cross_entropy']-records[l]['cross_entropy'])
            check(q==dict(seed=s,fixed=a.count(1),lost=a.count(-1),delta=means[-1],ce_change=costs[-1]),'counts')
        check(abs(c['mean']-sum(means)/2)<1e-14 and abs(c['sample_sd']-abs(means[0]-means[1])/math.sqrt(2))<1e-14 and abs(c['mean_ce_change']-sum(costs)/2)<1e-14,'aggregate')
        patterns[name]=dict(Counter(''.join({1:'+',-1:'-',0:'0'}[i] for i in z) for z in zip(*rows)))
        nets=np.array([sum(x[i] for x in rows) for i in order]);rg=np.random.default_rng(20270103);vals=[]
        for j in range(0,draws,100):vals.extend(nets[rg.integers(n,size=(min(draws-j,100),n))].sum(1)/(2*n))
        check(np.allclose(np.percentile(vals,[2.5,97.5]),c['interval'],rtol=0,atol=1e-14),'draws')
    return dict(checked=n*5,new=n*4,reused=n,draws=draws,patterns=patterns,max_ce_error=max(errs),prior_ce='Historical parent report pinned, no per-row parent logits.')


def original(a,y):
    v=read(pin(a.parent/'dev'/I.cr.MODEL/'prediction.json',ft.PRIOR_CACHE));q=read(pin(a.parent/'report.json',ft.PRIOR_REPORT))['results'][I.cr.MODEL];check(q=={k:t for k,t in v.items() if k!='predictions'} and q['dev_rows_sha256']==ev.ROWS and q['name']==I.cr.MODEL,'cached parent')
    check(v['n']==len(y) and v['correct']==int((ev.pa.binary(v['predictions'],len(y))==np.array(y)).sum()),'parent count');return v

def student(arch,f):
    model=WordPieceTransformer(**arch);model.load_state_dict(load_file(str(f)),strict=True);return model.eval().requires_grad_(False)

def write_hold(folder,key,x):
    path=folder/(key+'.npy')
    with path.open('xb') as f:np.save(f,x,allow_pickle=False)
    return sha256(path)

def evaluate(a):
    ft.location(a);path=a.out/'dev';check(a.freeze and (a.out/'freeze.json').is_file(),'freeze required')
    if a.stage=='score':check(not path.exists(),'refuse repeated inference')
    else:check(a.stage=='audit' and a.receipt and not (path/'audit.json').exists(),'receipt required or already audited')
    with fc.writer(a.out):
        tic=time.monotonic();proc=time.process_time();f=read(pin(a.out/'freeze.json',a.freeze));sp,ctx=ft.prepare(a);ft.package(a,sp)
        check(ft.queue(a,sp,ctx)==f,'joint freeze');reserved=[u for z in ctx[2] for u in z];check(digest(reserved)==sp['reserved_digest'] and len(reserved)==1136,'reserved')
        seq,keys,y=ev.inputs(a.sst,a.teacher);check(digest(seq)==ft.TOKEN and len(y)==872,'dev inputs')
        values={'parent':original(a,y)};marker=dict(protocol=a.pin,freeze=a.freeze,rows=ev.ROWS,ordered_inputs=ft.TOKEN,reserved=sp['reserved_digest'],parent=ft.PRIOR_CACHE,original_test_opened=False)
        if a.stage=='score':
            path.mkdir();save_new(path/'marker.json',encoded(marker));mh=sha256(path/'marker.json');caches={};hs={};summary={};deadline=time.monotonic()+240
            teacher,_=load_teacher(a.teacher);ref=I.cr.infer(reserved,teacher,'teacher',deadline);del teacher;hs['teacher']=write_hold(path,'teacher',ref)
            for k in ['parent',*I.NAMES]:
                if k=='parent':p=pin(a.parent/'arms'/sp['anchor']/'bundle/model.safetensors',sp['parent_model'])
                else:
                    endpoint=f['arms'][k]['endpoint'];p=pin(a.out/'arms'/k/'endpoint.safetensors',endpoint)
                model=student(sp['arch'],p)
                z=I.cr.infer(reserved,model,'student',deadline);hs[k]=write_hold(path,k,z);summary[k]=cm.results(ref,z)
                if k!='parent':
                    logits=ev.predict(model,seq);v=ev.cache_record(k,endpoint,logits,y,mh);ev.verify_cache(v,k,endpoint,y,mh);values[k]=v
                    save_new(path/(k+'.json'),encoded(v));caches[k]=sha256(path/(k+'.json'))
                del model
            check(time.monotonic()<deadline,'scoring cap');report=scores(keys,y,values);report.update(protocol=a.pin,freeze=a.freeze,diagnostic=summary,wall_s=time.monotonic()-tic,cpu_s=time.process_time()-proc,original_test_opened=False,nominee='unchanged seed201',scope=sp['scope'])
            save_new(path/'report.json',encoded(report));save_new(path/'receipt.json',encoded(dict(marker=mh,report=sha256(path/'report.json'),caches=caches,responses=hs)));print('receipt',sha256(path/'receipt.json'));return
        rc=read(pin(path/'receipt.json',a.receipt));r=read(pin(path/'report.json',rc['report']));check(read(pin(path/'marker.json',rc['marker']))==marker and r['freeze']==a.freeze and r['protocol']==a.pin,'marker')
        check(set(rc['caches'])==set(I.NAMES) and set(rc['responses'])==KEYS|{'teacher'} and set(r['diagnostic'])==KEYS,'sets')
        for k,h in rc['caches'].items():
            z=read(pin(path/(k+'.json'),h));check(z['marker']==rc['marker'] and z['name']==k and z['rows']==ev.ROWS and z['endpoint']==f['arms'][k]['endpoint'],'saved prediction identity');values[k]=z
        summaries={}
        for k,h in rc['responses'].items():
            z=np.load(pin(path/(k+'.npy'),h),allow_pickle=False);check(z.dtype==np.float32 and z.shape==(284,4,2) and np.isfinite(z).all(),'reserved layout');summaries[k]=z
        checks={k:cm.audit(summaries['teacher'],summaries[k],r['diagnostic'][k]) for k in sorted(KEYS)};v=audit_metrics(keys,y,values,r);v.update(receipt=a.receipt,protocol=a.pin,freeze=a.freeze,report=rc['report'],reserved=checks,distinct_synthetic_vectors=6816)
        save_new(path/'audit.json',encoded(v));print('audit',sha256(path/'audit.json'))

if __name__=='__main__':
    p=ft.parser();p.add_argument('stage',choices=['score','audit']);p.add_argument('--freeze',required=True);p.add_argument('--receipt');a=p.parse_args();fc.cpu(2);evaluate(a)

"""Scalar geometry of trusted local training payloads. No model forward, label or prediction reader."""
from pathlib import Path
import argparse,hashlib,math,json,os,re,resource,time

HERE=Path(__file__).resolve().parent
PINS={'design':'9b2a33123a66fd3bf904ab6856d592da4e7a581fb52ff46224599bfc25e72142',
      'execution':'d1c5e86dadbd49d0e6c5db16221bdf994ed41715361a658bfc58cb3599b7bba1',
      'protocol':'15fac3c773c01132a048ddd880e8c17944cdcc8de568df82835ac831a5fc80f4',
      'freeze':'6a8c87cb5c156b8316998b362a75cfac7c33bf49d29ce364cd975d2e7e69d592',
      'parent':'573582a9d01f1dd3465937e51277601bd64b17d65168233bcd93618f011997f7'}
NAMES=('557-true','557-null','563-true','563-null');STEPS=(71,142,213,284)
GROUPS=('positions','norms','block1','block2','block3','classifier')
FIXED='tokens.weight'
MIN_D=.5;MIN_G=.25;MIN_RETAIN=.75
BASIS={'C1':(.5,.5,0,0),'C2':(0,0,.5,.5),'D1':(1,-1,0,0),'D2':(0,0,1,-1),
       'G':(.25,.25,.25,.25),'S':(.25,.25,-.25,-.25),'A':(.25,-.25,.25,-.25),'X':(.25,-.25,-.25,.25)}

def require(ok,why):
    if not ok:raise ValueError(why)

def sha(f):
    require(f.absolute()==f.resolve() and f.is_file(),'input location')
    acc=hashlib.sha256();buf=bytearray(131072);view=memoryview(buf)
    with f.open('rb',buffering=0) as h:
        while True:
            n=h.readinto(buf)
            if not n:break
            acc.update(view[:n])
    return acc.hexdigest()

def pinned(f,expected):require(sha(f)==expected,'input digest '+f.name);return f
def read(f):return json.loads(f.read_bytes())
def canonical(v):return (json.dumps(v,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
def compact(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def t_hash(x):
    a=x.detach().cpu().contiguous();h=hashlib.sha256(str((str(a.dtype),list(a.shape))).encode());h.update(memoryview(a.numpy()).cast('B'));return h.hexdigest()
def module_hash(state):return compact({k:t_hash(x) for k,x in state.items()})

def group(k):
    if k=='positions.weight':return 'positions'
    if re.fullmatch(r'(norm|classifier\.0|layers\.[0-2]\.norm[12])\.(weight|bias)',k):return 'norms'
    if re.fullmatch(r'classifier\.[14]\.(weight|bias)',k):return 'classifier'
    if re.fullmatch(r'layers\.[0-2]\.(linear[12]\.(weight|bias)|self_attn\.(in_proj_(weight|bias)|out_proj\.(weight|bias)))',k):return 'block'+str(1+int(k.split('.')[1]))
    raise ValueError('unregistered parameter')

def report(gram,n):
    require(type(n) is int and n>0 and len(gram)==4 and all(len(v)==4 for v in gram),'layout')
    require(all(math.isfinite(x) and abs(x-gram[j][i])<=1e-12*max(1,abs(x)) for i,row in enumerate(gram) for j,x in enumerate(row)),'Gram')
    def dot(i,j):return math.fsum(BASIS[i][b]*BASIS[j][c]*gram[b][c] for b in range(4) for c in range(4))
    energy=math.fsum(gram[i][i] for i in range(4))/4;require(energy>=0,'energy')
    ss={k:dot(k,k) for k in BASIS};require(min(ss.values())>=-1e-12*max(1,energy),'negative squared length')
    norm={k:math.sqrt(max(v,0)) for k,v in ss.items()};parts={k:ss[k]/energy if energy else None for k in 'GSAX'}
    require(math.isclose(sum(ss[k] for k in 'GSAX'),energy,rel_tol=1e-11,abs_tol=1e-12),'decomposition')
    def cos(a,b):
        d=norm[a]*norm[b]
        if not d:return None
        v=dot(a,b)/d;require(abs(v)<=1+1e-10,'invalid cosine');return min(1.,max(-1.,v))
    ga=cos('G','A');return dict(parameters=n,gram=gram,energy=energy,rms_per_coordinate=math.sqrt(energy/n),norm=norm,fractions=parts,
        common_cos=cos('C1','C2'),differential_cos=cos('D1','D2'),within_557=cos('C1','D1'),within_563=cos('C2','D2'),grand_target_cos=ga,retained=None if ga is None else 1-ga*ga)

def gate(x):
    checks={name:val is not None and math.isfinite(val) and val>=cut for name,val,cut in [('consistent_difference',x['differential_cos'],MIN_D),('substantial_grand',x['fractions']['G'],MIN_G),('orthogonal_fraction',x['retained'],MIN_RETAIN)]}
    return dict(criteria=checks,eligible=all(checks.values()))

def operator(a):
    import numpy as np,torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    t0=time.monotonic();c0=time.process_time();pinned(HERE/'DESIGN.md',PINS['design']);base=a.study
    spec=read(pinned(base/'protocol.json',PINS['protocol']));fr=read(pinned(base/'freeze.json',PINS['freeze']));ex=read(pinned(a.execution,PINS['execution']))
    require(fr['protocol']==PINS['protocol'] and fr['original_test_opened'] is False and spec['original_test_opened'] is False and spec['checkpoints']==list(STEPS) and set(fr['arms'])==set(ex)==set(NAMES),'study')
    require(spec['parent_model']==PINS['parent'] and spec['anchor']=='old-l2sp-461','parent');parent=load_file(str(pinned(a.parent,PINS['parent'])))
    require(module_hash(parent)==spec['origin'] and t_hash(parent[FIXED])==spec['frozen_embedding'],'parent tensors')
    fields=sorted(set(parent)-{FIXED});sizes={k:sum(parent[n].numel() for n in fields if group(n)==k) for k in GROUPS}
    require(sum(sizes.values())==1797122 and min(sizes.values())>0 and len(fields)==45,'parameter inventory')
    for tag in NAMES:
        d=base/'arms'/tag;meta=ex[tag];done=fr['arms'][tag];require(read(pinned(d/'done.json',meta['done_sha256']))==done==meta['done'],'completion')
        require(len(meta['records'])==4 and done['name']==tag and done['steps']==284,'order');prev=None
        for n,q in zip(STEPS,meta['records']):
            f=d/f'step-{n:04d}'/'record.json';require(q['previous']==prev and q['binding']==done['binding'] and q['step']==n and canonical(q)==f.read_bytes(),'chain')
            prev=sha(f)
        require(prev==done['history'],'terminal link')
    summary={};count=0;after=0
    for j,step in enumerate(STEPS):
        states=[];refs={}
        for tag in NAMES:
            d=base/'arms'/tag;row=ex[tag]['records'][j];f=pinned(d/f'step-{step:04d}'/'state.pt',row['payload']);state=torch.load(f,weights_only=True,mmap=True,map_location='cpu');v=state['trainable']
            require(state['name']==tag and state['step']==step and state['binding']==row['binding'] and state['frozen']==spec['frozen_embedding'],'identity')
            require(sorted(v)==fields and all(v[k].shape==parent[k].shape and v[k].dtype==torch.float32 and torch.isfinite(v[k]).all() for k in fields),'tensors')
            require(len(state['trace'])==step and compact(state['trace'])==row['trace'] and t_hash(state['rng'])==row['rng'] and module_hash({**v,FIXED:parent[FIXED]})==row['student'],'state digest')
            require(refs.setdefault(tag[:3],(row['trace'],row['rng']))==(row['trace'],row['rng']),'unpaired')
            if step==284:
                final=load_file(str(pinned(d/'endpoint.safetensors',fr['arms'][tag]['endpoint'])))
                require(set(final)==set(parent) and torch.equal(final[FIXED],parent[FIXED]) and all(torch.equal(final[k],v[k]) for k in fields),'terminal tensors');after+=1;del final
            states.append(v);count+=1;del state,v
        grams={k:np.zeros((4,4),'f8') for k in GROUPS}
        for k in fields:
            ref=parent[k].numpy().ravel();kind=group(k)
            for start in range(0,len(ref),16384):
                sl=slice(start,start+16384);x=np.stack([v[k].numpy().ravel()[sl] for v in states]).astype('f8');x-=ref[sl].astype('f8');grams[kind]+=x@x.T
        g={k:report(grams[k].tolist(),sizes[k]) for k in GROUPS};g['all']=report(sum(grams.values()).tolist(),sum(sizes.values()));summary[str(step)]=g
        del states
    return dict(pins=PINS,source=sha(Path(__file__)),arm_order=list(NAMES),steps=list(STEPS),states=count,matched_endpoints=after,fixed_token_parameters=parent[FIXED].numel(),
        geometry=summary,terminal_rule=gate(summary['284']['all']),scope='Post-hoc geometry only; no inference, fitted models, evaluation data or new accuracy.',
        runtime=dict(torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),seconds=time.monotonic()-t0,cpu_s=time.process_time()-c0,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('study','execution','parent','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();require(not a.out.exists(),'prior output');v=operator(a)
    with a.out.open('xb') as f:f.write(canonical(v))
    print(sha(a.out),v['terminal_rule'],v['runtime'])
    for n,b in v['geometry'].items():
        z=b['all'];print(n,z['fractions'],'cosines',z['common_cos'],z['differential_cos'],z['grand_target_cos'],'retained',z['retained'])

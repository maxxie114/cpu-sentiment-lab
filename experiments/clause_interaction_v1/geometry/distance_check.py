"""Separate private route. Pairwise distances only; never evaluates a model."""
from pathlib import Path
import argparse,hashlib,itertools,json,math,resource,time

PIN='f562a841f215c4f3d35831bafe6154ce648ba7c5f0deb510f29d4140a1c0e401'
CATS=('positions','norms','block1','block2','block3','classifier')
ORDER=('557-true','557-null','563-true','563-null')

def require(b,label):
    if not b:raise ValueError(label)

def h(f):
    require(f.is_file() and f.absolute()==f.resolve(),'path');z=hashlib.sha256()
    with f.open('rb') as s:
        for chunk in iter(lambda:s.read(262144),b''):z.update(chunk)
    return z.hexdigest()

def read(f,pin):require(h(f)==pin,'file hash');return json.loads(f.read_bytes())

def categorize(key):
    parts=key.split('.')
    if parts[0]=='positions':return 'positions'
    if any('norm' in p for p in parts) or parts[:2]==['classifier','0']:return 'norms'
    if parts[0]=='layers':return CATS[2+int(parts[1])]
    if parts[0]=='classifier':return 'classifier'
    raise ValueError('unknown group')

def recover(dist):
    # Point 0 is the original parent. Other points are trained tensors without subtraction.
    return [[(dist[0][i]+dist[0][j]-dist[i][j])/2 for j in range(1,5)] for i in range(1,5)]

def check_run(a):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    t0=time.monotonic();doc=read(a.measurement,PIN);pins=doc['pins'];e=read(a.execution,pins['execution']);fr=read(a.study/'freeze.json',pins['freeze']);spec=read(a.study/'protocol.json',pins['protocol'])
    require(h(a.parent)==pins['parent']==spec['parent_model'],'origin');parent=load_file(str(a.parent));tokens=parent.pop('tokens.weight');delta=[];all_d={};count=0
    for index,step in enumerate((71,142,213,284)):
        all_d[str(step)]={};states=[parent]
        for name in ORDER:
            folder=a.study/'arms'/name
            if step==284:
                f=folder/'endpoint.safetensors';require(h(f)==fr['arms'][name]['endpoint'],'endpoint');q=load_file(str(f));require(torch.equal(q.pop('tokens.weight'),tokens),'token table')
            else:
                f=folder/f'step-{step:04d}'/'state.pt';require(h(f)==e[name]['records'][index]['payload'],'payload');q=torch.load(f,mmap=True,weights_only=True,map_location='cpu')['trainable']
            require(set(q)==set(parent),'tensors');states.append(q);count+=1
        by={c:[[0.]*5 for _ in range(5)] for c in CATS}
        for k in sorted(parent):
            g=by[categorize(k)];rows=[model[k].to(dtype=torch.float64).flatten() for model in states]
            for i,j in itertools.combinations(range(5),2):
                d=rows[i]-rows[j];g[i][j]+=float(torch.sum(d*d));g[j][i]=g[i][j]
        by['all']=[[math.fsum(x[i][j] for x in by.values()) for j in range(5)] for i in range(5)]
        for name,matrix in by.items():
            gram=recover(matrix);want=doc['geometry'][str(step)][name]['gram'];delta += [abs(gram[i][j]-want[i][j]) for i in range(4) for j in range(4)]
            all_d[str(step)][name]=[matrix[i][j] for i,j in itertools.combinations(range(5),2)]
        del states,q,rows
    require(len(delta)==448 and max(delta)<1e-10,'polarization');return dict(aggregate=PIN,order=['parent',*ORDER],source=h(Path(__file__)),states=count,intermediate_payloads=12,terminal_bundles=4,
        compared_entries=len(delta),max_abs_gram_error=max(delta),distances_squared=all_d,order_description='upper triangle in lexicographic index order, diagonal omitted',
        elapsed_s=time.monotonic()-t0,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['study','execution','measurement','parent','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=check_run(a)
    with a.out.open('x') as f:json.dump(out,f,sort_keys=True,allow_nan=False,indent=2);f.write('\n')
    print(h(a.out),{k:v for k,v in out.items() if k not in ('order','distances_squared','order_description')})

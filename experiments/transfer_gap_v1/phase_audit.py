"""Inspect only completed seed-503 training diagnostics; never run a model."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from signal_audit import require,verify

PROTOCOL='7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920'
DONE={
    '503-replay':'47d4d1ea2da8e3a6002382aa0a1f8faa551ee2fb0ed5e0831b83b06732e41f25',
    '503-edit':'3395937dd264cc29c0fa931d59f700406c1859deedfaaa1e78b10c6e62fa6efb',
    '503-anneal':'7858b31141913235da1a81a3f8546505aee9b371a04c9858bebb66114c7abfb3'}


def describe(x):
    a=np.asarray(x,dtype=np.float64);require(a.ndim==1 and len(a)>0 and np.isfinite(a).all() and a.min()>=0,'norms')
    return dict(steps=len(a),above_one=int((a>1.).sum()),percent_above_one=float(100*(a>1.).mean()),
                median=float(np.median(a)),p95=float(np.quantile(a,.95)))


def audit(run):
    import torch
    torch.set_num_threads(1)
    protocol=json.loads(verify(run/'protocol.json',PROTOCOL).read_bytes());results={}
    for name,h in DONE.items():
        d=run/'arms'/name;done=json.loads(verify(d/'done.json',h).read_bytes())
        require(done['steps']==5082 and done['initial']==protocol['initial']['503'],'identity')
        final=d/'step-5082';r=json.loads(verify(final/'record.json',done['history']).read_bytes())
        require(r['binding']==done['binding'] and r['step']==5082,'checkpoint')
        state=torch.load(verify(final/'state.pt',r['payload']),map_location='cpu',weights_only=True,mmap=True)
        stats=state['stats'];raw=json.dumps(stats,separators=(',',':'),sort_keys=True).encode()
        require(hashlib.sha256(raw).hexdigest()==r['diagnostics'] and len(stats)==5082,'stats')
        norms=[v[1] for v in stats]
        results[name]=dict(expanded=describe(norms[:4830]),first_expanded_pass=describe(norms[:690]),
                           last_expanded_pass=describe(norms[4140:4830]),root=describe(norms[4830:]))
        del state
    return dict(protocol=PROTOCOL,scope='First completed three-arm seed only. Pre-clip global gradient norms. No forward pass or held scores.',arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit(a.run)
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(result,indent=2))

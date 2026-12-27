"""Capacity check only: no original token IDs, labels, scores or new checkpoint."""
from pathlib import Path
from types import SimpleNamespace
import time, hashlib, numpy as np, torch, sys
import depth_study as d
import frozen_cache as f
import engine as e
from depth_engine import DepthEngine
from probe import Synthetic
f.cpu(2);p=Path('teacher-v1/base');s=f.read(Path('depth-run-v1/protocol.json'));cfg=f.read(Path('pr27/configs/repr-prespecified.json'));o=s['origin']['503'];assert f.runtime()==s['runtime']
def a(key):
 item=p/(key+'.npy');assert f.sha256(item)==f.read(p/'record.json')['arrays'][key];return np.load(item,allow_pickle=False)
lens=a('lengths');source=a('source_ix');roots=a('root_ix');dummy=SimpleNamespace(seq=[range(int(x)) for x in lens],roots=roots.tolist(),gold=np.zeros(66215,dtype=np.uint8));plan=e.plan(dummy,503,f.read(Path('prospective-v1/protocol.json'))['per_pass']['503']);assert f.digest(plan)==o['plan']
widths=[int(lens[ix+source[other].tolist()].max()) for ix,other in plan];print('next 230 widths: mean/max',np.mean(widths[230:460]),max(widths[230:460]),flush=True)
m=DepthEngine(cfg,d.LAYOUT,503,6,o['shared']);assert m.start==o['initial'];data=Synthetic(cfg);batch=(list(range(96)),list(range(12)))
# Include neighboring long draws, then the true sequence of workload shapes. All payloads are noise.
seq=[12,25,32,20,16,31,64,64]+widths[230:460];t0=time.monotonic();peak=0
for i,w in enumerate(seq):
 mem={x.split()[0]:int(x.split()[1]) for x in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines()};anon=(mem['anon']+mem['kernel'])/2**20;peak=max(peak,anon)
 if anon>3740:raise RuntimeError('memory headroom insufficient')
 if i==8:tic=time.monotonic();cpu=time.process_time()
 data.prepare(w);m.update(data,batch)
 if i==5:
  state=m.snapshot('toy');v=dict(student=e.module_hash(state['student']),head=e.module_hash(state['head']),trace=f.digest(state['trace']),diagnostics=f.digest(state['stats']),rng=e.tensor_hash(state['rng']),moments=f.digest([[e.tensor_hash(arg) for arg in x.values()] for x in state['optimizer']['state'].values()]))
  assert f.digest(v)=='bfa61207283ae3ceed0a2f4da5123821716f10d2d82a4189addfe5ac56611f24';print('synthetic state check passed',flush=True);del state
 if i in (7,37,87,137,187,237):print('step',i+1,'peak RSS',e.rss_mb(),'peak sampled group',round(peak,1),'elapsed',round(time.monotonic()-t0,2),flush=True)
print('next-230 synthetic average step s',(time.monotonic()-tic)/230,'CPU s',time.process_time()-cpu,flush=True)

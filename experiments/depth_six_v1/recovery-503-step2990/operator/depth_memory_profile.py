"""Synthetic-only comparison of allocator-level recovery settings. No dataset."""
import sys,time,json
from pathlib import Path
import torch
import frozen_cache as f
import depth_study as d
import engine as e
from depth_engine import DepthEngine
from probe import Synthetic
f.cpu(2);root=Path('depth-run-v1');s=f.read(root/'protocol.json');cfg=f.read(Path('pr27/configs/repr-prespecified.json'));o=s['origin']['503'];assert f.runtime()==s['runtime'];m=DepthEngine(cfg,d.LAYOUT,503,6,o['shared']);assert m.start==o['initial']
data=Synthetic(cfg);main=list(range(96));aux=list(range(12));tic=time.monotonic();start_peak=0;peak_group=0

def usage():
 r=Path('/proc/self/status').read_text();fields={k.split(':')[0]:int(k.split()[1]) for k in r.splitlines() if k.startswith(('RssAnon:','VmHWM:'))};mem={x.split()[0]:int(x.split()[1]) for x in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines()};return fields['RssAnon']/1024,fields['VmHWM']/1024,(mem['anon']+mem['kernel'])/(1<<20)

t=None
for i,w in enumerate([12,25,32,20,16,31]+([64]+f.read(Path('depth-v1/probe.json'))['probes']['6']['sample_widths'][0][::2]+f.read(Path('depth-v1/probe.json'))['probes']['6']['sample_widths'][0][1::2][::-1] if sys.argv[1]=='widths' else [] if sys.argv[1]=='match' else [64,58,32,48,64,6,13,23,21,5,21,18,45,60,19,20,22,38,28,23,21,17,30,48,13,15,16,8,35,27,40,18,55])):
 if usage()[2]>3760:raise RuntimeError('resource stop before stress')
 data.prepare(w);m.update(data,(main,aux));a,b,g=usage();start_peak=max(start_peak,a);peak_group=max(peak_group,g)
 if i==6:t=time.monotonic()
 if i==5:
  state=m.snapshot('toy');v=dict(student=e.module_hash(state['student']),head=e.module_hash(state['head']),trace=f.digest(state['trace']),diagnostics=f.digest(state['stats']),rng=e.tensor_hash(state['rng']),moments=f.digest([[e.tensor_hash(arg) for arg in x.values()] for x in state['optimizer']['state'].values()]))
  print('synthetic identity',f.digest(v),flush=True);del state
 if i in (5,6,10,15,23,38):print('step',i+1,'anonymous after update MiB',round(a,1),'max RSS MiB',round(b,1),'total anon+kernel MiB',round(g,1),flush=True)
print('synthetic',i+1,'elapsed',time.monotonic()-tic,'sampled anon MiB',start_peak,'peak group after update MiB',peak_group)

if t is not None:print('profile estimated time per update', (time.monotonic()-t)/(i-6))

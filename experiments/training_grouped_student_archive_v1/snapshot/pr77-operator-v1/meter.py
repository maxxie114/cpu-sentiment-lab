import subprocess,resource,sys,time,datetime,json,os
from pathlib import Path
f=Path(sys.argv[1]);assert not f.exists() and not f.with_suffix('.pid').exists();t=time.monotonic();child=subprocess.Popen(sys.argv[2:]);
with f.with_suffix('.pid').open('x') as p:print(child.pid,file=p,flush=True)
r=child.wait();m=resource.getrusage(resource.RUSAGE_CHILDREN)
with f.open('x') as p:json.dump(dict(seconds=time.monotonic()-t,rss_KiB=m.ru_maxrss,exit=r,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),p);p.write('\n')
sys.exit(r)

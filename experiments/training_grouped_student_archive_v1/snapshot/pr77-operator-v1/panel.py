"""Owner-only independent checks. No scoring, tensor load, or update of production records."""
import sys,os,re,hashlib,json,shutil,zipfile,datetime
from pathlib import Path
W=Path.cwd().resolve();assert Path.cwd()==W
C=W/'gs-adapter-download';sys.path.insert(0,str(C));import guard as g
P=W/'pr77-operator-v1';R=W/'grouped-student-run-v1';names=g.names();assert len(names)==30
run='03b02fe6832e6b46c9d1c0de701c04901100de64eeed5c4a4279f607b7b38feb'
tg='1a6d330482c92b1cd11c09891e6f56c8cf30c3d6b80d330bbd4489ecb9beb571'
pin='3d5e91994ad96f56d6d9d73a2a30179b10b68f5de0d366d804169b6d103fc08e';pkg='1a3e5e80a1b1bd3bb7c60bb8a3606d70b65e2cd60814054fb2685757ff873a35'
H=g.filehash;rd=g.read;assert __debug__ and H(R/'lock.json')==run and H(R/'targets.json')==tg and H(R/'protocol.json')==pin and H(P/'verified-teachers.json')=='ea851c61a515c5744abdcd5cf668e72db4e318a3856fc3a7370afaec65aebb0c';assert H(R/'roster.json')==rd(R/'lock.json')['roster'] and H(C/'guard.py')=='6e5020eca5317bf35e495833fab2872b985d90e9748db1719503890263177562'

def watch():
 folder=R/'arms';finished=[k for k in names if (folder/k/'done.json').exists()];assert names[:len(finished)]==finished
 logs=(P/'fit-01.log').read_text().splitlines();verified=[x.split()[2] for x in logs if x.startswith('Verified terminal')];assert verified==names[:len(verified)] and len(verified)<=len(finished)
 opened=list(folder.glob('*/clock/*.open'));closed=list(folder.glob('*/clock/*.closed'));n=len(verified)
 data=[rd(folder/k/'done.json') for k in verified];times=[x['charged_s'] for x in data];allocated=sum((folder/k/'step-1104/state.pt').stat().st_size for k in verified);print('Closed terminal count',n,'of 30, updates',n*1104,'reservations opened/closed',len(opened),len(closed),'terminal bytes',allocated)
 if times:print('arm clock seconds, min mean max',*[round(v,3) for v in (min(times),sum(times)/len(times),max(times))]);print('longest closed segment',round(max(rd(p)['elapsed'] for p in closed),4))
 print('Free',shutil.disk_usage(W).free,'next completed-boundary minimum',g.c.space(n),'freeze?',(R/'freeze.json').exists(),'score?',(R/'scores').exists())

def inspect(name):
 assert name in names;d=R/'arms'/name;arm=rd(d/'done.json');t=rd(d/'step-1104/record.json',arm['terminal']);m=rd(d/'midpoint.json',arm['midpoint']);rng=rd(d/'rng.json',arm['post_rng']);fp=d/'step-1104/state.pt';sz=fp.stat().st_size
 assert arm['arm']==name and arm['model']==t['model'] and arm['steps']==t['step']==len(rng)==1104 and t['bytes']==sz<=13500000 and H(fp)==t['payload'] and t['binding']==m['binding']==arm['binding'] and arm['trace']==t['trace'] and m['step']==552 and m['rng']==rng[551] and t['rng']==rng[-1]
 assert g.clocks(d/'clock',arm['binding'])==(arm['charged_s'],arm['ledger']) and 0<arm['charged_s']<=180
 return dict(terminal=t,done=arm,done_hash=H(d/'done.json'),midpoint=m)

def freeze_barrier():
 assert (P/'fit-01.status').read_text().strip()=='0' and (P/'fit-01.log').read_text().splitlines()[-1]=='finished prefix 30 of 30'
 assert not any((R/n).exists() for n in ('freeze.json','scores','execution.json'));assert g.prefix(R/'arms')==names

def full():
 freeze_barrier();assert not list((R/'witnesses').iterdir());g.exact(R,{'lock.json','roster.json','protocol.json','arms','witnesses','.writer','teachers','targets.json','target-start.json'});g.clean_tree(R)
 code=g.package(W/'sst-grouped-student-adapter-v1.zip',pkg,pin);assert code['plan']['order']==names
 rows={k:inspect(k) for k in names};assert len(set(t['terminal']['model'] for t in rows.values()))==len(set(t['terminal']['payload'] for t in rows.values()))==30
 assert len({t['done']['initial'] for t in rows.values()})==2 and all(len({t['done']['initial'] for k,t in rows.items() if k.split('-')[1]==s})==1 for s in ('601','607'))
 for k in range(5):
  for s in ('601','607'):
   cohort=[rows[f'{k}-{s}-{m}'] for m in g.MODES];assert len({t['done']['target'] for t in cohort})==3
   for key in ('terminal','midpoint'):assert len({(t[key]['rng'],t[key]['trace']) for t in cohort})==1
 assert len(list((R/'arms').glob('*/clock/*.closed')))==90 and sum(r['terminal']['step'] for r in rows.values())==33120
 assert sum(r['terminal']['bytes'] for r in rows.values())<=405000000
 assert g.stage_guard(R,30)>=g.c.space(30)
 manifest=dict(run=run,targets=tg,protocol=pin,package=pkg,entries=[dict(arm=k,bytes=v['terminal']['bytes'],payload=v['terminal']['payload'],done=v['done_hash'],step=1104) for k,v in rows.items()]);print('terminal inventory',g.save(P/'terminal-inventory.json',manifest));watch()

def snapshot(mode):
 assert mode in ('teachers','terminals','freeze','final');archive=P/('private-pr77-'+mode+'.zip');assert not archive.exists()
 if mode=='teachers':
  files=[R/k for k in ['lock.json','protocol.json','roster.json','target-start.json','targets.json']]+sorted((R/'teachers').glob('*/*/*'));assert len(files)==80
  files += [P/('verified-teachers.json'),P/'admit.json',P/'admit-check.log']+[P/(s+'-01.'+t) for s in ('lock','targets') for t in ('log','elapsed','status')]
 elif mode=='terminals':
  freeze_barrier();files=sorted(f for f in (R/'arms').rglob('*') if f.is_file() and f.name!='state.pt');assert len(files)==300
  files += [P/'terminal-inventory.json',P/'fit-01.log',P/'fit-01.elapsed',P/'fit-01.status',P/'storage-index.json']
 elif mode=='freeze':
  files=[R/'freeze.json',R/'execution.json']+sorted((R/'witnesses').glob('*.json'))+sorted((P/'custody').glob('*.json'))+[P/'witness-index.json',P/'freeze-01.log',P/'freeze-01.status',P/'freeze-01.elapsed'];assert len(list((R/'witnesses').glob('*.json')))==30
 else:
  files=sorted((R/'scores').glob('*.json'))+[P/(s+'-01.'+t) for s in ('score','audit') for t in ('log','elapsed','status')];assert len(files)==41 and rd(R/'scores/audit.json')['verified']
 assert all(f.resolve()==f and f.is_file() and f.stat().st_nlink==1 and f.name!='state.pt' and f.stat().st_size<=8_000_000 for f in files);receipts={str(f.relative_to(W)):H(f) for f in files};assert len(receipts)==len(files) and sum(f.stat().st_size for f in files)<13_500_000
 with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for fn in receipts:z.write(W/fn,fn)
  z.writestr('INVENTORY.json',g.encode(dict(run=run,targets=tg,stage=mode,sha256=receipts)))
 with zipfile.ZipFile(archive) as z:
  assert len(z.namelist())==len(receipts)+1 and z.testzip() is None and json.loads(z.read('INVENTORY.json'))['sha256']==receipts
  assert all(g.hx(z.read(fn))==h==H(W/fn) for fn,h in receipts.items())
 print('private metadata',mode,len(receipts),'verified files plus inventory',archive.stat().st_size,H(archive));print('free',shutil.disk_usage('.').free)

if __name__=='__main__':
 if sys.argv[1]=='watch':watch()
 elif sys.argv[1]=='verify':full()
 elif sys.argv[1]=='backup':snapshot(sys.argv[2])
 else:raise ValueError('unknown action')

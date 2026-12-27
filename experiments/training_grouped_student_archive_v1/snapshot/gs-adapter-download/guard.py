"""Offline source, disk and run-state guards. No model imports, network calls or cleanup."""
import os,json,math,stat,hashlib,shutil,zipfile,fcntl,contextlib,re,sys
from pathlib import Path
import contracts as c
from contracts import ROOT,check,digest,tag,valid,load,pin,sha,names,FOLDS,SEEDS,MODES
PREFLIGHT='0b3cc24561232e80fa3d37ff194a2fc550714b1e1886f55ebc6383e91271db0b'
PLANLIB='e66a7108e58ea0e55ffd6d94110e0fcc699c33337fe81f17f83d4ef397b5c881'
VERIFIER='0b833c91bbcd16d66591c56823af9cc3273a0164aee4639e87465a7ef3696e7e'
TREE='fdf49fd0a920b761ffc3df19e2e1a2d9ccf1ec226c0874573b9240768766b841'
AMBIENT={'paired_core.py':'f5629c376ae76d7cdba46fe80cd67b9591a7695c6bf4f2640bcc61dedf3c11bc','edit_screen.py':'2362922ab5569046ceb13379a14e76da1559dcb40dc306bc0ff57847b655893a'}
COMMANDS=('lock','targets','fit','witness','freeze','score','audit')
SOURCES='contracts.py guard.py runtime.py students.py analysis.py independent.py execute.py synthetic.py test_guards.py test_analysis.py test_runtime.py verify_adapter.py RUNBOOK.md'.split()
PAYLOADS=set(SOURCES)|{'protocol.json','README.md','tests.log','synthetic.json','admission.json'}

def hx(data):return hashlib.sha256(data).hexdigest()
def stream(f,limit=None):
    n=0;h=hashlib.sha256()
    for z in iter(lambda:f.read(131072),b''):
        n+=len(z);check(limit is None or n<=limit,'length limit');h.update(z)
    return n,h.hexdigest()
def regular(p):
    check(p.is_file() and not p.is_symlink() and p.absolute()==p.resolve() and p.stat().st_nlink==1,'regular unique file: '+p.name);return p
def filehash(p):
    with regular(p).open('rb') as f:return stream(f)[1]
def exact(path,keys):
    check(path.is_dir() and path.absolute()==path.resolve() and {v.name for v in path.iterdir()}==set(keys) and not any(v.is_symlink() for v in path.iterdir()),'inventory: '+path.name)
def encode(t):return (json.dumps(t,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def read(p,key=None):
    data=regular(p).read_bytes();check(key is None or hx(data)==key,'evidence hash: '+p.name);return json.loads(data)
def sync(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def create(p):p.mkdir();sync(p.parent)
def save(p,obj):
    data=encode(obj)
    with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    sync(p.parent);return hx(data)

def admission(free,n=0,initial=False):
    due=c.space(n,initial);check(type(free) is int and free>=due,f'storage: {free} < {due}');return due

def allocated(root):return sum(p.stat().st_blocks*512 for p in [root,*root.rglob('*')])
def protect(out,inputs):
    check(out.is_absolute() and out==out.resolve() and out.parent.is_dir() and not out.is_symlink(),'canonical dated output')
    for p in [ROOT,*inputs]:
        t=p.resolve();check(out!=t and out not in t.parents and t not in out.parents,'source/output overlap')

def clean_tree(out):
    for p in out.rglob('*'):
        st=p.lstat();check(not p.name.startswith('.pending') and (stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink==1)),'unsafe or partial entry')

@contextlib.contextmanager
def writer(root,first):
    # Lock the existing parent before even the first mkdir; this lock never replaces an old lock file.
    fd=os.open(root.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if first:check(not root.exists(),'run already exists');create(root)
        check(root.is_dir() and root.resolve()==root,'missing run');clean_tree(root)
        with (root/'.writer').open('xb' if first else 'r+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
    finally:os.close(fd)

def prefix(folder):
    check(folder.is_dir() and not folder.is_symlink(),'arms folder');dirs=list(folder.iterdir());check(all(p.is_dir() and not p.is_symlink() for p in dirs),'arm type')
    order=names();done=[n for n in order if (folder/n/'done.json').is_file()];c.prefix(done,[p.name for p in dirs]);return done

def clocks(path,binding):
    keys={f'{i:04d}.{s}' for i in range(3) for s in ('open','closed')};exact(path,keys);total=0.;windows=[];hashes={}
    for i in range(3):
        start=path/f'{i:04d}.open';stop=path/f'{i:04d}.closed';a=read(start);b=read(stop);h=filehash(start);check(a==dict(binding=binding,prior=total,maximum=min(c.WINDOW,c.CAP-total)) and set(b)=={'opening','elapsed'} and b['opening']==h,'ledger chain')
        windows.append(b['elapsed']);total=c.ledger(windows)['charged'];hashes[start.name]=h;hashes[stop.name]=filehash(stop)
    check(c.ledger(windows)['closed'],'unclosed arm');return total,digest(hashes)

def stage_guard(root,n,initial=False):
    here=root if root.exists() else root.parent;free=shutil.disk_usage(here).free;admission(free,n,initial)
    if root.is_dir():
        stage=sum(allocated(root/p) for p in ['teachers','targets.json','roster.json','protocol.json','lock.json','target-start.json'] if (root/p).exists())
        check(stage<=c.STAGE,'teacher staging cap')
        extra=allocated(root)-stage-sum(t.stat().st_blocks*512 for t in (root/'arms').glob('*/step-*/state.pt'))
        check(extra<=c.MISC,'incidental cap')
    return free

def package(path,pin_zip,protocol_sha):
    check(valid(pin_zip) and valid(protocol_sha),'package digest required');pin(path,pin_zip);check(sha(ROOT/'protocol.json')==protocol_sha,'external protocol pin')
    with zipfile.ZipFile(path) as z:
        names=z.namelist();check(set(names)==PAYLOADS|{'SHA256SUMS'} and len(names)==len(set(names)) and z.testzip() is None,'release inventory')
        for n in names:check(z.read(n)==regular(ROOT/n).read_bytes(),'archive mismatch: '+n)
        entries=[x.split('  ',1) for x in z.read('SHA256SUMS').decode().splitlines()];check(len(entries)==len(PAYLOADS) and {v for _,v in entries}==PAYLOADS and all(hx(z.read(n))==v for v,n in entries),'release hashes')
    p=load(ROOT/'protocol.json',protocol_sha);check(p==specification(),'adapter pin');return p

def specification():
    pin(ROOT/'contracts.py',PLANLIB)
    return dict(name='grouped-student-adapter-v1',base=c.BASE,pr27=TREE,preflight=PREFLIGHT,parents=c.PINS,helpers=c.HELPERS,ambient=AMBIENT,plan=c.blueprint(),
        initial_bytes=c.space(initial=True),prestudent_bytes=c.space(),floor=c.FLOOR,staging=c.STAGE,terminal=c.STATE,buffer=c.TRANSFER,incidentals=c.MISC,
        sources={k:sha(ROOT/k) for k in SOURCES},executable_actions=list(COMMANDS),pretrained_teacher=False,wordpiece_segmentation=True,selection='terminal only',original_dev_opened=False,original_test_opened=False)

def receipt(path,root,arm,record,source,reference):
    check(arm in names() and valid(reference),'witness identity');terminal=record['terminal'];target=root/'arms'/arm/f"step-{terminal['step']:04d}"/'state.pt';st=regular(target).stat()
    check(0<terminal['bytes']==st.st_size<=c.STATE and filehash(target)==terminal['payload'],'original payload')
    check(not path.exists() and not path.is_symlink(),'duplicate witness')
    check(all(read(t)['private_reference_digest']!=reference for t in path.parent.glob('*.json')),'duplicate backup identity')
    fd=os.fstat(source.fileno());check((fd.st_dev,fd.st_ino)!=(st.st_dev,st.st_ino),'same inode')
    size,h=stream(source,c.TRANSFER);check(size==terminal['bytes'] and h==terminal['payload'],'returned copy mismatch')
    check(filehash(target)==h,'source changed during verification')
    return save(path,dict(arm=arm,done=record['done_hash'],bytes=size,payload=h,private_reference_digest=reference))

def witnesses(root,records,all_required):
    folder=root/'witnesses';files={p.name for p in folder.iterdir()};wanted={k+'.json' for k in records};check(files<=wanted and (not all_required or files==wanted),'recovery receipts');seen=set();out={}
    for n in sorted(files):
        k=n[:-5];t=records[k];p=folder/n;v=read(p);ref=v['private_reference_digest'];check(valid(ref) and ref not in seen and v==dict(arm=k,done=t['done_hash'],payload=t['terminal']['payload'],bytes=t['terminal']['bytes'],private_reference_digest=ref),'witness binding');seen.add(ref);out[k]=filehash(p)
    return out

"""Build deterministic-layout source, model, and optimizer-state research archives."""
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

root=Path('/agent/workspace/recovery')
release=root/'consistency-release'; release.mkdir(exist_ok=True)

def addtree(z,path,prefix,skip=()):
    for p in sorted(path.rglob('*')):
        if not p.is_file() or any(s in p.parts for s in skip): continue
        z.write(p,str(Path(prefix)/p.relative_to(path)))

def make_source():
    target=release/'sst-cpu-consistency-source-report.zip'
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        addtree(z,root/'rdrop-study','rdrop-study',skip=('__pycache__','.pytest_cache','.git'))
        for name in ['rdrop-run','anchor-run']:
            for p in sorted((root/name).rglob('*')):
                if p.is_file() and 'bundle' not in p.parts and p.name!='resume.pt':
                    z.write(p,str(Path(name)/p.relative_to(root/name)))
        for n in ['rdrop-pretrain-tests.log','rdrop-final-tests.log']:
            z.write(root/n,n)
    return target

def make_models():
    target=release/'sst-cpu-consistency-models.zip'
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        addtree(z,root/'candidate','candidate')
        for name in ['rdrop-run','anchor-run']:
            for p in sorted((root/name/'arms').glob('*/bundle/*')):
                if p.is_file():z.write(p,str(Path(name)/p.relative_to(root/name)))
    return target

def make_resume():
    target=release/'sst-cpu-consistency-optimizer-states.zip'
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for name in ['rdrop-run','anchor-run']:
            for p in sorted((root/name/'arms').glob('*/resume.pt')):
                z.write(p,str(Path(name)/p.relative_to(root/name)))
    return target

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()

if __name__=='__main__':
    files=[make_source(),make_models(),make_resume()]
    for p in files:
        with ZipFile(p) as z:
            bad=z.testzip()
            if bad:raise ValueError('Corrupt ZIP member: '+bad)
        print(p.name,p.stat().st_size,sha(p),flush=True)
    (release/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
    print('manifest',sha(release/'SHA256SUMS.txt'),flush=True)

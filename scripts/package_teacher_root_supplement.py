"""Package the completed teacher-root study without replacing earlier archives."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery'); release=root/'teacher-root-release';release.mkdir(exist_ok=True)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def path_add(z,p,prefix):
    z.write(p,str(Path(prefix)/p.relative_to(root/prefix)))

source=release/'sst-teacher-root-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for prefix in ['teacher-study','teacher-root-run']:
        for p in sorted((root/prefix).rglob('*')):
            if not p.is_file() or any(x in p.parts for x in ['__pycache__','.pytest_cache','.git']):continue
            if prefix=='teacher-root-run' and ('bundle' in p.parts or p.name=='resume.pt'):continue
            path_add(z,p,prefix)
    for n in ['teacher-pretrain-tests.log','teacher-final-tests.log']:z.write(root/n,n)

models=release/'sst-teacher-root-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    prefix='teacher-root-run'
    for p in sorted((root/prefix/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or p.name=='resume.pt'):path_add(z,p,prefix)

for p in (source,models):
    with ZipFile(p) as z:
        bad=z.testzip()
        if bad:raise ValueError('Corrupt ZIP: '+bad)
    print(p.name,p.stat().st_size,sha(p),flush=True)
(release/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in (source,models)))
print('manifest',sha(release/'SHA256SUMS.txt'),flush=True)

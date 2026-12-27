"""Package the additive instance-contrastive study and frozen checkpoints."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'instance-study';out=root/'instance-release';out.mkdir(exist_ok=True)
files=['src/cpu_sentiment/instance_root.py','src/cpu_sentiment/instance_geometry.py','tests/test_instance_root.py',
       'docs/research/SST_INSTANCE_ROOT.md','docs/research/SST_INSTANCE_RESULTS.md','docs/research/SST_INSTANCE_RECOVERY.md',
       'scripts/package_instance_supplement.py']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

source=out/'sst-instance-root-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for n in files:z.write(study/n,'overlay/'+n)
    for p in sorted((root/'instance-run-v2').rglob('*')):
        if p.is_file() and 'bundle' not in p.parts and p.name!='resume.pt':z.write(p,str(p.relative_to(root)))
    for p in sorted((root/'instance-run').rglob('*')):
        if p.is_file():z.write(p,str(Path('historical/instance-run-audit-v1')/p.relative_to(root/'instance-run')))
    for n in ['instance-pretrain-tests.log','instance-pretrain-tests-v2.log','instance-final-tests.log','instance-geometry.log']:
        z.write(root/n,'logs/'+n)
    z.write('/agent/background-bash/bash_32a9b0e5.log','logs/training-console.log')

models=out/'sst-instance-root-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in sorted((root/'instance-run-v2'/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or p.name=='resume.pt'):z.write(p,str(p.relative_to(root)))
for p in [source,models]:
    with ZipFile(p) as z:
        bad=z.testzip()
        if bad:raise ValueError('Corrupt ZIP member: '+bad)
    print(p.name,p.stat().st_size,sha(p),flush=True)
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in [source,models]))
print('manifest',sha(out/'SHA256SUMS.txt'),flush=True)

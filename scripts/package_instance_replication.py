"""Archive the additive frozen new-seed replication and optimizer states."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'replicate-study';out=root/'replicate-release';out.mkdir(exist_ok=True)
files=['src/cpu_sentiment/instance_replication.py','src/cpu_sentiment/replication_geometry.py','tests/test_instance_replication.py',
       'docs/research/SST_INSTANCE_REPLICATION.md','docs/research/SST_INSTANCE_REPLICATION_RESULTS.md',
       'docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md','scripts/package_instance_replication.py']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

source=out/'sst-instance-replication-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for n in files:z.write(study/n,'overlay/'+n)
    for p in sorted((root/'replicate-run').rglob('*')):
        if p.is_file() and 'bundle' not in p.parts and p.name not in ('resume.pt','.writer.lock'):
            z.write(p,str(p.relative_to(root)))
    for n in ['replicate-pretrain-tests.log','replicate-final-tests.log','replicate-geometry.log']:
        z.write(root/n,'logs/'+n)
    z.write('/agent/background-bash/bash_4ddd9a95.log','logs/training-console.log')
models=out/'sst-instance-replication-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in sorted((root/'replicate-run'/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or p.name=='resume.pt'):z.write(p,str(p.relative_to(root)))
for p in [source,models]:
    with ZipFile(p) as z:
        bad=z.testzip()
        if bad:raise ValueError('Corrupt ZIP member: '+bad)
    print(p.name,p.stat().st_size,sha(p),flush=True)
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in [source,models]))
print('manifest',sha(out/'SHA256SUMS.txt'),flush=True)

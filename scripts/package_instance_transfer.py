"""Archive an additive transfer study, models, and every optimizer checkpoint."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'transfer-study';out=root/'transfer-release';out.mkdir(exist_ok=True)
files=['src/cpu_sentiment/instance_transfer.py','src/cpu_sentiment/transfer_geometry.py','tests/test_instance_transfer.py',
       'docs/research/SST_INSTANCE_TRANSFER.md','docs/research/SST_INSTANCE_TRANSFER_RESULTS.md',
       'docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md','scripts/package_instance_transfer.py']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

source=out/'sst-instance-transfer-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for n in files:z.write(study/n,'overlay/'+n)
    for p in sorted((root/'transfer-run').rglob('*')):
        if p.is_file() and 'bundle' not in p.parts and 'checkpoints' not in p.parts and p.name!='.writer.lock':
            z.write(p,str(p.relative_to(root)))
    z.write(root/'pretext-base'/'source-archive.zip','pretext-base/source-archive.zip')
    for n in ['transfer-pretrain-tests.log','transfer-final-tests.log','transfer-geometry.log']:
        z.write(root/n,'logs/'+n)
    z.write('/agent/background-bash/bash_ecba14a9.log','logs/training-console.log')

models=out/'sst-instance-transfer-final-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in sorted((root/'transfer-run'/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or ('checkpoints' in p.parts and 'step-0063' in p.parts)):
            z.write(p,str(p.relative_to(root)))

intermediates=[]
for seed in (431,433):
    target=out/f'sst-instance-transfer-intermediate-seed{seed}.zip';intermediates.append(target)
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for arm in ('sham','instance'):
            for step in ('step-0016','step-0032','step-0048'):
                folder=root/'transfer-run'/'arms'/f'{arm}-{seed}'/'checkpoints'/step
                for p in sorted(folder.iterdir()):
                    if p.is_file():z.write(p,str(p.relative_to(root)))

files=[source,models]+intermediates
for p in files:
    with ZipFile(p) as z:
        bad=z.testzip()
        if bad:raise ValueError('Corrupt ZIP member: '+bad)
    print(p.name,p.stat().st_size,sha(p),flush=True)
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
print('manifest',sha(out/'SHA256SUMS.txt'),flush=True)

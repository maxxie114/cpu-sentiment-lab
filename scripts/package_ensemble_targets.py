"""Archive additive training-target mixture study and all optimizer checkpoints."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'ensemble-study';out=root/'ensemble-release';out.mkdir(exist_ok=True)
files=['src/cpu_sentiment/ensemble_phrase_cache.py','src/cpu_sentiment/ensemble_phrase_train.py',
       'tests/test_ensemble_phrase_cache.py','tests/test_ensemble_phrase_train.py',
       'docs/research/SST_ENSEMBLE_TARGETS.md','docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md',
       'docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md','scripts/package_ensemble_targets.py']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

source=out/'sst-ensemble-targets-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for n in files:z.write(study/n,'overlay/'+n)
    for p in sorted((root/'ensemble-run').rglob('*')):
        if p.is_file() and 'bundle' not in p.parts and 'checkpoints' not in p.parts and p.name!='.writer.lock':z.write(p,str(p.relative_to(root)))
    for n in ['ensemble-pretrain-tests.log','ensemble-final-tests.log']:
        z.write(root/n,'logs/'+n)
    z.write('/agent/background-bash/bash_1280056f.log','logs/training-console.log')
models=out/'sst-ensemble-targets-final-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in sorted((root/'ensemble-run'/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or ('checkpoints' in p.parts and 'step-0038' in p.parts)):
            z.write(p,str(p.relative_to(root)))
intermediate=[]
for seed in (461,467):
    p=out/f'sst-ensemble-targets-intermediate-seed{seed}.zip';intermediate.append(p)
    with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for step in ('step-0016','step-0032'):
            folder=root/'ensemble-run'/'arms'/f'ensemble-{seed}'/'checkpoints'/step
            for q in sorted(folder.iterdir()):
                if q.is_file():z.write(q,str(q.relative_to(root)))
files=[source,models]+intermediate
for p in files:
    with ZipFile(p) as z:
        bad=z.testzip()
        if bad:raise ValueError('Corrupt ZIP member: '+bad)
    print(p.name,p.stat().st_size,sha(p),flush=True)
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
print('manifest',sha(out/'SHA256SUMS.txt'),flush=True)

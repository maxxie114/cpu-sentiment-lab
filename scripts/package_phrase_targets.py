"""Archive additive phrase-target research without redistributing raw SST trees."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'phrase-study';out=root/'phrase-release';out.mkdir(exist_ok=True)
files=['src/cpu_sentiment/phrase_target_data.py','src/cpu_sentiment/phrase_target_train.py','src/cpu_sentiment/phrase_target_probe.py',
       'tests/test_phrase_target_data.py','tests/test_phrase_target_train.py','configs/research-phrase-target-v1.json',
       'docs/research/SST_PHRASE_TARGETS.md','docs/research/SST_PHRASE_TARGETS_RESULTS.md',
       'docs/research/SST_PHRASE_TARGETS_RECOVERY.md','scripts/package_phrase_targets.py']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

source=out/'sst-phrase-targets-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for n in files:z.write(study/n,'overlay/'+n)
    for p in sorted((root/'phrase-run-v2').rglob('*')):
        if p.is_file() and 'bundle' not in p.parts and 'checkpoints' not in p.parts and p.name!='.writer.lock':z.write(p,str(p.relative_to(root)))
    for p in sorted((root/'phrase-audit-v1').rglob('*')):
        if p.is_file():z.write(p,str(Path('historical/phrase-audit-v1')/p.relative_to(root/'phrase-audit-v1')))
    for n in ['phrase-pretrain-tests.log','phrase-final-tests.log','phrase-probe.log']:
        z.write(root/n,'logs/'+n)
    z.write('/agent/background-bash/bash_9104b1b6.log','logs/training-console.log')
models=out/'sst-phrase-targets-final-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in sorted((root/'phrase-run-v2'/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or ('checkpoints' in p.parts and 'step-0038' in p.parts)):
            z.write(p,str(p.relative_to(root)))
intermediate=[]
for seed in (461,467):
    p=out/f'sst-phrase-targets-intermediate-seed{seed}.zip';intermediate.append(p)
    with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for arm in ('teacher','gold'):
            for step in ('step-0016','step-0032'):
                folder=root/'phrase-run-v2'/'arms'/f'{arm}-{seed}'/'checkpoints'/step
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

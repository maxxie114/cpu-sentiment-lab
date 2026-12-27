"""Archive additive composition study without redistributing raw SST tree text."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'composition-study';out=root/'composition-release';out.mkdir(exist_ok=True)
files=['src/cpu_sentiment/composition_data.py','src/cpu_sentiment/composition_triples.py','src/cpu_sentiment/composition_probe.py',
       'tests/test_composition_data.py','tests/test_composition_triples.py','tests/test_composition_probe.py',
       'configs/research-composition-triples-v1.json','docs/research/SST_COMPOSITION_TRIPLES.md',
       'docs/research/SST_COMPOSITION_RESULTS.md','docs/research/SST_COMPOSITION_RECOVERY.md','scripts/package_composition_triples.py']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

source=out/'sst-composition-triples-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for n in files:z.write(study/n,'overlay/'+n)
    for p in sorted((root/'composition-run-v2').rglob('*')):
        if p.is_file() and 'bundle' not in p.parts and 'checkpoints' not in p.parts and p.name!='.writer.lock':z.write(p,str(p.relative_to(root)))
    for p in sorted((root/'composition-audit-v1').rglob('*')):
        if p.is_file():z.write(p,str(Path('historical/composition-audit-v1')/p.relative_to(root/'composition-audit-v1')))
    for n in ['composition-pretrain-tests.log','composition-final-tests.log','composition-probe.log']:
        z.write(root/n,'logs/'+n)
    z.write('/agent/background-bash/bash_173e1484.log','logs/training-console.log')

models=out/'sst-composition-triples-final-models-optimizers.zip'
with ZipFile(models,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in sorted((root/'composition-run-v2'/'arms').rglob('*')):
        if p.is_file() and ('bundle' in p.parts or ('checkpoints' in p.parts and 'step-0064' in p.parts)):
            z.write(p,str(p.relative_to(root)))

intermediate=[]
for seed in (449,457):
    p=out/f'sst-composition-triples-intermediate-seed{seed}.zip';intermediate.append(p)
    with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for arm in ('swapped','true'):
            for step in ('step-0016','step-0032','step-0048'):
                folder=root/'composition-run-v2'/'arms'/f'{arm}-{seed}'/'checkpoints'/step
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

"""Publish additive coverage evidence and all model/optimizer checkpoints."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'coverage-study';out=root/'coverage-release';out.mkdir(exist_ok=True)
files=sorted((study/'src/cpu_sentiment').glob('phrase_coverage_*.py'))+sorted((study/'tests').glob('test_phrase_coverage_*.py'))+sorted((study/'docs/research').glob('SST_PHRASE_COVERAGE_*.md'))
files += [study/'scripts'/x for x in ('rebuild_coverage_cohorts.py','audit_coverage_root_overlap.py','package_phrase_coverage.py')]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
source=out/'sst-phrase-coverage-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
 for p in files:z.write(p,'overlay/'+str(p.relative_to(study)))
 for p in sorted((root/'coverage-run').rglob('*')):
  if p.is_file() and 'bundle' not in p.parts and 'checkpoints' not in p.parts and p.name not in ('.writer.lock','cohorts.json'):
   z.write(p,str(p.relative_to(root)))
 for n in ('coverage-pretrain-tests.log','coverage-pr24-clean-tests.log'):
  z.write(root/n,'logs/'+n)
 for id,name in [('bash_ed39b7df','fit-console.log'),('bash_caa46003','freeze-console.log'),('bash_3e9f76fd','dev-console.log')]:
  z.write('/agent/background-bash/'+id+'.log','logs/'+name)
archives=[source]
for seed in (461,467):
 p=out/f'sst-phrase-coverage-final-seed{seed}.zip';archives.append(p)
 with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
  for arm in ('old','broad'):
   d=root/'coverage-run'/'arms'/f'{arm}-{seed}'
   for q in sorted((d/'bundle').rglob('*')):
    if q.is_file():z.write(q,str(q.relative_to(root)))
   for q in sorted((d/'checkpoints'/'step-0038').iterdir()):
    if q.is_file():z.write(q,str(q.relative_to(root)))
 p=out/f'sst-phrase-coverage-intermediate-seed{seed}.zip';archives.append(p)
 with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
  for arm in ('old','broad'):
   for step in ('step-0016','step-0032'):
    for q in sorted((root/'coverage-run'/'arms'/f'{arm}-{seed}'/'checkpoints'/step).iterdir()):
     if q.is_file():z.write(q,str(q.relative_to(root)))
for p in archives:
 with ZipFile(p) as z:
  bad=z.testzip()
  if bad:raise ValueError('Corrupt ZIP member '+bad)
 print(p.name,p.stat().st_size,sha(p),flush=True)
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in archives))
print('manifest',sha(out/'SHA256SUMS.txt'),flush=True)

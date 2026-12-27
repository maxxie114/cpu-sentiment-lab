"""Package additive symmetric study evidence, all models and optimizer states."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path('/agent/workspace/recovery');study=root/'matched-study';out=root/'matched-release';out.mkdir(exist_ok=True)
files=[study/'src/cpu_sentiment/phrase_symmetric_data.py',study/'src/cpu_sentiment/phrase_symmetric_train.py',
       study/'tests/test_phrase_symmetric_data.py',study/'tests/test_phrase_symmetric_train.py',
       *sorted((study/'docs/research').glob('SST_SYMMETRIC_SCREEN_*.md')),
       study/'scripts/build_symmetric_precommit.py',study/'scripts/package_symmetric_screen.py']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
source=out/'sst-symmetric-screen-source-report.zip'
with ZipFile(source,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
 for p in files:z.write(p,'overlay/'+str(p.relative_to(study)))
 for p in sorted((root/'matched-run').rglob('*')):
  if p.is_file() and 'bundle' not in p.parts and 'checkpoints' not in p.parts and p.name!='.writer.lock':z.write(p,str(p.relative_to(root)))
 for n in ('matched-precommit-tests.log','matched-pr25-clean-tests.log'):z.write(root/n,'logs/'+n)
 for id,name in [('bash_310b11bc','selection-console.log'),('bash_d6da24da','fit-console.log'),('bash_113c5bc5','freeze-console.log'),('bash_87e60093','dev-console.log')]:
  z.write('/agent/background-bash/'+id+'.log','logs/'+name)
archives=[source]
for seed in (461,467):
 p=out/f'sst-symmetric-screen-final-seed{seed}.zip';archives.append(p)
 with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
  for arm in ('old','broad'):
   d=root/'matched-run'/'arms'/f'{arm}-{seed}'
   for q in sorted((d/'bundle').rglob('*')):
    if q.is_file():z.write(q,str(q.relative_to(root)))
   for q in sorted((d/'checkpoints'/'step-0024').iterdir()):
    if q.is_file():z.write(q,str(q.relative_to(root)))
 p=out/f'sst-symmetric-screen-intermediate-seed{seed}.zip';archives.append(p)
 with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
  for arm in ('old','broad'):
   for q in sorted((root/'matched-run'/'arms'/f'{arm}-{seed}'/'checkpoints/step-0016').iterdir()):
    if q.is_file():z.write(q,str(q.relative_to(root)))
for p in archives:
 with ZipFile(p) as z:
  bad=z.testzip()
  if bad:raise ValueError('Corrupt ZIP member '+bad)
 print(p.name,p.stat().st_size,sha(p),flush=True)
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in archives))
print('manifest',sha(out/'SHA256SUMS.txt'),flush=True)

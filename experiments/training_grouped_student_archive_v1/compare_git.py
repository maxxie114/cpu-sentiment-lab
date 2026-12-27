"""Offline, read-only content comparison with an existing checkout. No fetch or study execution."""
import hashlib,json,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
if len(sys.argv) not in (2,3):raise SystemExit('python -B compare_git.py REPO [REF]')
repo=Path(sys.argv[1]).resolve();ref=sys.argv[2] if len(sys.argv)==3 else 'HEAD'
def git(*a):return subprocess.check_output(['git','-C',str(repo),*a])
commit=git('rev-parse','--verify','--end-of-options',ref+'^{commit}').strip().decode();db={}
for line in git('ls-tree','-r','-z',commit).split(b'\0'):
 if not line:continue
 head,k=line.split(b'\t',1);mode,typ,oid=head.split()
 if typ==b'blob':db.setdefault(oid.decode(),[]).append(k.decode(errors='replace'))
fmt=git('rev-parse','--show-object-format').strip().decode();print('Compared with',commit);matched=missing=0
for path in sorted((here/'snapshot').rglob('*')):
 if not path.is_file():continue
 b=path.read_bytes();oid=hashlib.new(fmt,b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest();rel=path.relative_to(here)
 if oid in db:matched+=1
 else:missing+=1;print('NO BYTE MATCH',rel)
print('identical',matched,'absent or different',missing,'(includes redacted scripts and new records)')

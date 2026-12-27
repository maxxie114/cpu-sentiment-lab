"""Package metadata-only evaluation planning files with a SHA256 manifest."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
root=Path(__file__).parent
files=['EVALUATION_PROTOCOL.md','review_roster.json','validate_roster.py','test_validate_roster.py',
       'validation-tests.log','validation-summary.json','package_protocol.py']
out=root/'independent-sentiment-evaluation-protocol.zip'
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    for f in files:z.write(root/f,'evaluation-protocol/'+f)
with ZipFile(out) as z:
    bad=z.testzip()
    if bad:raise ValueError(bad)
h=hashlib.sha256(out.read_bytes()).hexdigest()
(root/'SHA256SUMS.txt').write_text(f'{h}  {out.name}\n')
print(out.name,h)

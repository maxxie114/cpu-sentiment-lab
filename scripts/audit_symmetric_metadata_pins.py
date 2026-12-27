"""Post-run audit of indirect metadata hash bindings; reads no test data."""
import hashlib,json
from pathlib import Path

ROOT=Path('/agent/workspace/recovery')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 prev=json.loads((ROOT/'coverage-run/lock.json').read_text());older=json.loads((ROOT/'phrase-run-v2/lock.json').read_text())
 fit=json.loads((ROOT/'matched-run/lock.json').read_text());pre=json.loads((ROOT/'matched-run/precommit.json').read_text())
 assert sha(ROOT/'coverage-run/lock.json')==pre['inputs']['coverage-run/lock.json']
 assert sha(ROOT/'phrase-run-v2/lock.json')==pre['inputs']['phrase-run-v2/lock.json']
 rows=[('coverage-run/teacher-broad.json','broad_teacher_meta_sha256',prev),
       ('coverage-run/reduced-feasibility.json','reduced_feasibility_sha256',prev),
       ('coverage-run/feasibility.json','strict_feasibility_sha256',prev),
       ('coverage-run/amended-feasibility.json','amended_feasibility_sha256',prev),
       ('phrase-run-v2/teacher.json','old_teacher_meta_sha256',older)]
 records=[]
 for path,key,old_lock in rows:
  actual=sha(ROOT/path);old_key='teacher_meta_sha256' if path=='phrase-run-v2/teacher.json' else key
  r={'path':path,'sha256':actual,'direct_precommit_input_entry':path in pre['inputs'],
     'matches_predecessor_lock':old_lock.get(old_key)==actual,'matches_symmetric_fit_lock':fit.get(key)==actual}
  if not r['matches_predecessor_lock'] or not r['matches_symmetric_fit_lock']:raise ValueError('Metadata hash mismatch: '+path)
  records.append(r)
 out={'stage':'post-fit post-freeze post-dev','predecessor_locks_directly_listed_in_precommit':True,'files':records,
      'original_test_opened':False,'limitation':'Original precommit omitted direct entries for these files. Their currently observed bytes match hashes in predecessor and fit locks; this is not proof against transient substitution or an independently timestamped precommit.'}
 p=ROOT/'matched-run/postfit-indirect-metadata-audit.json'
 if p.exists():
  if json.loads(p.read_text())!=out:raise ValueError('Existing audit differs')
 else:p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print(json.dumps(out,indent=2));print('audit_sha256',sha(p))
if __name__=='__main__':main()

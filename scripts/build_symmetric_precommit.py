"""Build a public pre-selection design+code+input hash package without train texts."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,platform,scipy,torch,numpy,transformers,tokenizers,safetensors,pyarrow
from cpu_sentiment import phrase_symmetric_data as sel
from cpu_sentiment.data import sha256
from cpu_sentiment.util import put_json,cpu
from cpu_sentiment.scratch_data import SHARD


def main():
    cpu(1);study=Path('.').resolve();root=study.parent;out=root/'matched-run'
    # Validate the exact approved inventory BEFORE hashing any data files.
    sel.tree.validate_inputs(root/'data',root/'candidate',root/'tree-data/tree-a.txt',root/'tree-data/tree-b.txt',study/'configs/repr-prespecified.json')
    for n in ('precommit.json','precommit.zip','precommit-proof.json','selection.json','lock.json'):
        if (out/n).exists():raise ValueError('Refusing to overwrite or commit after selection: '+n)
    src=sorted((study/'src/cpu_sentiment').glob('*.py'))+sorted((study/'tests').glob('test_*.py'))
    src+=[study/'configs/repr-prespecified.json',study/'configs/research-phrase-target-v1.json',
          study/'docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md',study/'scripts/build_symmetric_precommit.py']
    if not (study/'src/cpu_sentiment/phrase_symmetric_train.py').is_file() or not (study/'tests/test_phrase_symmetric_train.py').is_file():raise ValueError('Trainer and tests must be present before precommit')
    sources={str(p.relative_to(study)):sha256(p) for p in src}
    names=['candidate/model.safetensors','candidate/model.json','candidate/vocab.txt','candidate/freeze.json',
      'tree-data/tree-a.txt','tree-data/tree-b.txt','phrase-run-v2/freeze.json','phrase-run-v2/lock.json',
      'phrase-run-v2/teacher.safetensors','phrase-run-v2/anchor.safetensors',
      *['coverage-run/'+n for n in sel.EXPECTED],
      *['teacher/'+n for n in sorted(sel.cache.ASSETS)]]
    for n in ('sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',SHARD):
        names.append('data/'+n)
    inputs={n:sha256(root/n) for n in names}
    for name,h in sel.EXPECTED.items():
        if inputs['coverage-run/'+name]!=h:raise ValueError('Prior input changed: '+name)
    for n,h in sel.cache.ASSETS.items():
        if inputs['teacher/'+n]!=h:raise ValueError('Teacher changed: '+n)
    for n,h in sel.tree.BASE_HASHES.items():
        if inputs['candidate/'+n]!=h:raise ValueError('Candidate changed: '+n)
    if any('.test' in n.lower() for n in inputs):raise ValueError('Test material in inputs')
    runtime=sel.runtime()
    identity=dict(study='symmetric-screen-v1',selection_salt=sel.SALT,base_commit='122ba7ccb8c4cc6204110847d99f65b92029338f',
       sources=sources,inputs=inputs,runtime=runtime,note='Published before this follow-up selection; prior reused-dev research was already observed; no independent timestamp claimed.',
       original_test_opened=False,private_training_texts_in_package=False)
    put_json(out/'precommit.json',identity)
    include=['src/cpu_sentiment/phrase_symmetric_data.py','src/cpu_sentiment/phrase_symmetric_train.py',
             'tests/test_phrase_symmetric_data.py','tests/test_phrase_symmetric_train.py',
             'docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md','scripts/build_symmetric_precommit.py']
    with ZipFile(out/'precommit.zip','w',ZIP_DEFLATED) as z:
        z.write(out/'precommit.json','precommit.json')
        for p in include:z.write(study/p,'overlay/'+p)
    with ZipFile(out/'precommit.zip') as z:
        if z.testzip():raise ValueError('Precommit ZIP corrupt')
    print('identity_sha256',sha256(out/'precommit.json'))
    print('archive_sha256',sha256(out/'precommit.zip'))
    print('source_files',len(sources),'input_files',len(inputs),'public package excludes raw training texts')
if __name__=='__main__':main()

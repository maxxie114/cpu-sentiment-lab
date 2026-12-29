"""Evaluate the unchanged IMDb classical teacher against the joint Transformer."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cpu_sentiment.data import load_split
from cpu_sentiment.research_imdb import cleaned,vec_for,weight,metrics


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,r):p.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    w=a.archive/'full-review-distillation-v2';teacher=w/'teacher';joint=a.archive/'joint-sft-dpo-v1'
    frozen=read(teacher/'freeze.json')['models']['classical']
    for name,h in frozen['sha256'].items():assert sha(teacher/name)==h
    meta=read(teacher/'model.json');vocab=read(teacher/'vocab.json');z=np.load(teacher/'weights.npz',allow_pickle=False)
    assert sorted(vocab.values())==list(range(len(vocab))) and len(vocab)==len(z['coef'])==len(z['scales'])
    vector=vec_for(meta['view'],vocab=vocab)
    source=a.archive/'imdb-final-transfer/test-00000-of-00001.parquet'
    assert sha(source)=='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
    sstfolder=a.archive/'full-review-sst-transfer-v1/sst'
    freeze=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),teacher=frozen,
        imdb_sha256=sha(source),sst_files={p.name:sha(p) for p in sstfolder.glob('*.test')},
        student_predictions={d:sha(joint/f'test-{d}.npz') for d in ('imdb','sst')},
        student_nomination_sha256=sha(joint/'nomination.json'),sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/cpu_sentiment/research_imdb.py']},
        rule='Fixed zero margin; positive iff margin > 0. Equal weight per dataset. No fitting, tuning, or model selection.')
    for domain,h in freeze['student_predictions'].items():assert h==read(joint/'verification.json')[domain]['sha256']
    save(a.out/'freeze.json',freeze)
    table=pq.read_table(source).to_pydict();rows=load_split(sstfolder,'test')
    datasets={'imdb':(table['text'],np.array(table['label'])),'sst':([r.text for r in rows],np.array([r.label for r in rows]))}
    results={};verification={}
    for domain,(texts,y) in datasets.items():
        scores=[]
        for start in range(0,len(texts),512):
            x=vector.transform([cleaned(t) for t in texts[start:start+512]])
            scores.extend(np.asarray(weight(x,z['scales'],meta['mode'])@z['coef']+z['bias']).ravel().tolist())
        scores=np.asarray(scores,dtype=np.float64)
        assert np.isfinite(scores).all() and len(scores)==len(y)
        student=np.load(joint/f'test-{domain}.npz');assert np.array_equal(y,student['labels'])
        if domain=='imdb':
            old=w/'test-predictions/classical_teacher.npy'
            assert sha(old)==read(w/'test-report.json')['predictions']['classical_teacher.npy']
            assert np.array_equal(scores>0,np.load(old)>0)
            assert int(((scores>0)==y).sum())==22993
        path=a.out/f'{domain}-predictions.npz'
        np.savez_compressed(path,teacher_logits=scores,student_logits=student['logits'],labels=y)
        teacher_correct=(scores>0)==y;student_correct=(student['logits']>0)==y
        result=dict(teacher=metrics(y,scores),student=metrics(y,student['logits']),
          student_minus_teacher=float(student_correct.mean()-teacher_correct.mean()),
          teacher_only_correct=int((teacher_correct&~student_correct).sum()),student_only_correct=int((student_correct&~teacher_correct).sum()))
        loaded=np.load(path)
        for name in ('teacher','student'):
            recount=sum(int((float(s)>0)==int(label)) for s,label in zip(loaded[name+'_logits'],loaded['labels']))
            assert recount==result[name]['correct']
        verification[domain]=dict(n=len(y),teacher_correct=result['teacher']['correct'],student_correct=result['student']['correct'],sha256=sha(path),independently_recounted=True)
        results[domain]=result;print(domain,json.dumps(result),flush=True)
    means={name:float(np.mean([results[d][name]['accuracy'] for d in ('imdb','sst')])) for name in ('teacher','student')}
    report=dict(results=results,equal_dataset_mean=means,teacher_reaches_85=means['teacher']>=.85,student_beats_teacher=means['student']>means['teacher'],student_minus_teacher_mean=means['student']-means['teacher'],freeze_sha256=sha(a.out/'freeze.json'),test_reused=True,
       limitation='Teacher was trained on IMDb only; joint student additionally received SST training labels. This compares deployed frozen models, not a matched-data architecture trial. Teacher original IMDb train/test overlaps remain as previously disclosed.')
    save(a.out/'results.json',report);save(a.out/'verification.json',verification)
    print('COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()

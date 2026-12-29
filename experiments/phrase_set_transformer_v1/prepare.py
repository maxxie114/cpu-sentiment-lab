"""Training-only phrase IDs and teacher supervision; test text is exclusion-only."""
import argparse,gzip,hashlib,json,sys,time
from array import array
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cpu_sentiment.data import load_split,HASHES
from cpu_sentiment.scratch_data import merge,read_phrases,key,SHARD
from cpu_sentiment.research_imdb import cleaned,vec_for,weight
from tokenizer import encode

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 w=a.archive/'full-review-distillation-v2';teacher=w/'teacher';tf=read(teacher/'freeze.json')['models']['classical']
 for n,h in tf['sha256'].items():assert sha(teacher/n)==h
 vocab=read(teacher/'vocab.json');meta=read(teacher/'model.json');z=np.load(teacher/'weights.npz');v=vec_for(meta['view'],vocab=vocab)
 original=pq.read_table(w/'data/train-00000-of-00001.parquet').to_pydict();gold=read(w/'dataset/private-gold-indices.json')
 sf=a.archive/'final-evaluation-2026-12-27/data';dev=load_split(sf/'sst','dev');roots=load_split(sf/'sst','train')
 test=a.archive/'full-review-sst-transfer-v1/sst/stsa.binary.test';assert sha(test)==HASHES[test.name]
 exclude=[r.text for r in dev]+[line.split(maxsplit=1)[1] for line in test.read_text().splitlines()]
 imdbtest=a.archive/'imdb-final-transfer/test-00000-of-00001.parquet';assert sha(imdbtest)=='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
 excluded_imdb=pq.read_table(imdbtest,columns=['text'])['text'].to_pylist()+[original['text'][i] for i in gold['dev']]
 roots,expanded,audit=merge(roots,read_phrases(sf/SHARD),exclude+excluded_imdb)
 kept={key(r.text) for r in expanded};roots=[r for r in roots if key(r.text) in kept];rk={key(r.text) for r in roots};phrases=[r for r in expanded if key(r.text) not in rk]
 forbidden={hashlib.sha256(cleaned(s).encode()).hexdigest() for s in exclude}
 pools={
  'sst_roots':[(r.text,r.label) for r in roots],
  'sst_phrases':[(r.text,r.label) for r in phrases],
  'imdb_gold':[(original['text'][i],original['label'][i]) for i in gold['fit'] if hashlib.sha256(cleaned(original['text'][i]).encode()).hexdigest() not in forbidden]}
 pseudo=[]
 with gzip.open(w/'pseudo_reviews.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line)
   assert hashlib.sha256(cleaned(r['text']).encode()).hexdigest()==r['review_sha256']
   if r['review_sha256'] not in forbidden:pseudo.append((r['text'],-1))
 pools['imdb_pool']=pseudo
 groups={};allrows=[]
 for name,rows in pools.items():groups[name]=[len(allrows),len(allrows)+len(rows)];allrows.extend(rows)
 groups['sst_dev']=[len(allrows),len(allrows)+len(dev)];allrows.extend((r.text,r.label) for r in dev)
 groups['imdb_dev']=[len(allrows),len(allrows)+len(gold['dev'])];allrows.extend((original['text'][i],original['label'][i]) for i in gold['dev'])
 flat=array('i');offsets=[0];labels=[];margins=[]
 for start in range(0,len(allrows),256):
  batch=allrows[start:start+256];x=v.transform([cleaned(s) for s,y in batch]);x.sort_indices()
  scores=np.asarray(weight(x,z['scales'],meta['mode'])@z['coef']+z['bias']).ravel()
  for j,(text,label) in enumerate(batch):
   ids=(x.indices[x.indptr[j]:x.indptr[j+1]]+1).tolist() or [len(vocab)+1]
   if start==0:assert ids==encode(text,vocab),'Tokenizer mismatch'
   flat.extend(ids);offsets.append(len(flat));labels.append(label);margins.append(float(scores[j]))
  if start%8192==0:print('PREPARE',start,len(allrows),flush=True)
 values={'tokens':np.asarray(flat,dtype=np.int32),'offsets':np.asarray(offsets,dtype=np.int64),'labels':np.asarray(labels,dtype=np.int8),'teacher':np.asarray(margins,dtype=np.float32)}
 for name,value in values.items():np.save(a.out/(name+'.npy'),value)
 fields=np.stack((z['scales'],z['coef'],z['scales']*z['coef'],z['scales']**2),axis=1)
 center=fields.mean(0);scale=fields.std(0);aux=((fields-center)/scale).astype(np.float32)
 np.save(a.out/'aux-targets.npy',aux)
 save(a.out/'aux-normalization.json',dict(center=center.tolist(),scale=scale.tolist(),training_only=True))
 save(a.out/'vocab.json',vocab)
 metric={}
 for name in ('sst','imdb'):
  lo,hi=groups[name+'_dev'];y=values['labels'][lo:hi];t=values['teacher'][lo:hi]
  metric[name]=dict(n=len(y),correct=int(((t>0)==y).sum()),accuracy=float(((t>0)==y).mean()))
 assert metric['sst']['correct']==693 and metric['imdb']['correct']==2863
 report=dict(groups=groups,total_rows=len(allrows),vocab_size=len(vocab)+2,teacher_validation=metric,sst_audit=audit,
  all_phrase_ids_retained=True,teacher_arrays_are_training_targets_only=True,teacher=tf,
  source_sha256=sha(Path(__file__)),tokenizer_sha256=sha(Path(__file__).with_name('tokenizer.py')),test_labels_loaded=False)
 save(a.out/'audit.json',report)
 save(a.out/'ready.json',dict(files={p.name:sha(p) for p in a.out.iterdir() if p.is_file()},created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 print('DATA READY',json.dumps({k:v for k,v in report.items() if k in ('groups','total_rows','teacher_validation')}),flush=True)
if __name__=='__main__':main()

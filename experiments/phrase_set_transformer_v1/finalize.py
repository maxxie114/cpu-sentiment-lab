"""Score only a validation-qualified frozen standalone phrase Transformer."""
import argparse,hashlib,json,shutil,sys,time,zipfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from model import PhraseTransformer,pack
from tokenizer import encode
from prepare import ROOT,read,save,sha
sys.path.insert(0,str(ROOT/'src'))
from cpu_sentiment.data import load_split

def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);a=p.parse_args();w=a.work
 if (w/'test-start.json').exists():raise RuntimeError('Final scoring already started; preserve existing evidence')
 nomination=read(w/'nomination.json');freeze=read(w/'training-freeze.json');best=nomination['selected']
 assert nomination['training_freeze_sha256']==sha(w/'training-freeze.json') and sha(Path(best['file']))==best['weights_sha256']
 for name,h in freeze['sources'].items():assert sha(Path(__file__).parent/name)==h
 baseline=read(w/'data/audit.json')['teacher_validation']
 assert all(best['validation'][d]['correct']>baseline[d]['correct'] for d in ('imdb','sst'))
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False)
 assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.30)
 m=PhraseTransformer(**freeze['arch']).cuda();m.load_state_dict(load_file(best['file']));m.eval()
 vocab=read(w/'data/vocab.json')
 save(w/'test-start.json',dict(nomination_sha256=sha(w/'nomination.json'),time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 test=a.archive/'imdb-final-transfer/test-00000-of-00001.parquet';assert sha(test)=='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
 imdb=pq.read_table(test).to_pydict();sst=load_split(a.archive/'full-review-sst-transfer-v1/sst','test')
 datasets={'imdb':(imdb['text'],np.array(imdb['label'])),'sst':([r.text for r in sst],np.array([r.label for r in sst]))}
 result={};verification={}
 for domain,(texts,y) in datasets.items():
  seq=[encode(t,vocab) for t in texts];scores=[];start=0
  with torch.inference_mode():
   while start<len(seq):
    end=start;maximum=0
    while end<len(seq) and end-start<64:
     nxt=max(maximum,len(seq[end]))
     if end>start and nxt*(end-start+1)>freeze['config']['token_budget']:break
     end+=1;maximum=nxt
    scores.extend(m(pack(seq[start:end],'cuda')).float().cpu().tolist());start=end
  z=np.array(scores);assert np.isfinite(z).all() and len(z)==len(y)
  path=w/f'test-{domain}.npz';np.savez_compressed(path,logits=z,labels=y)
  correct=int(((z>0)==y).sum());loaded=np.load(path)
  assert sum(int((float(s)>0)==int(t)) for s,t in zip(loaded['logits'],loaded['labels']))==correct
  teacher_correct={'imdb':22993,'sst':1439}[domain]
  result[domain]=dict(n=len(y),correct=correct,accuracy=correct/len(y),teacher_correct=teacher_correct,teacher_accuracy=teacher_correct/len(y),beats_teacher=correct>teacher_correct,loss=float(np.mean(np.logaddexp(0,z)-y*z)))
  verification[domain]=dict(sha256=sha(path),independently_recounted=True,correct=correct)
  print('FINAL TEST',domain,json.dumps(result[domain]),flush=True)
 result['beats_teacher_on_both']=all(result[d]['beats_teacher'] for d in ('imdb','sst'))
 result['equal_dataset_mean']=sum(result[d]['accuracy'] for d in ('imdb','sst'))/2
 result['nomination_sha256']=sha(w/'nomination.json');result['test_reused']=True
 save(w/'test-results.json',result);save(w/'verification.json',verification)
 bundle=w/'selected-model';bundle.mkdir()
 shutil.copy2(best['file'],bundle/'model.safetensors');shutil.copy2(w/'data/vocab.json',bundle/'vocab.json')
 for name in ('model.py','tokenizer.py','predict.py'):shutil.copy2(Path(__file__).with_name(name),bundle/name)
 save(bundle/'model.json',dict(arch=freeze['arch'],weights_sha256=best['weights_sha256'],teacher_needed_at_inference=False,result=result))
 with zipfile.ZipFile(w/'phrase-set-transformer-v1-models.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in bundle.iterdir():z.write(p,'selected-model/'+p.name)
  for p in (w/'checkpoints').glob('*.safetensors'):
   if '-aux' not in p.name:z.write(p,'checkpoints/'+p.name)
  for p in w.glob('*.json'):z.write(p,'evidence/'+p.name)
  for p in w.glob('test-*.npz'):z.write(p,'evidence/'+p.name)
 save(w/'complete.json',dict(status='final_evaluation_complete',result=result,archive_sha256=sha(w/'phrase-set-transformer-v1-models.zip')))
 print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()

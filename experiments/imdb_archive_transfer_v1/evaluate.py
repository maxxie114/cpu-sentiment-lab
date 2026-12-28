"""IMDb transfer evaluation: immutable SST models, native first-64-token input."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
from transformers import BertTokenizerFast
from safetensors.torch import load_file
R=Path(__file__).resolve().parents[2]
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load_module('archive_eval',R/'experiments/final_archive_evaluation_v1/evaluate_archive.py')
p=argparse.ArgumentParser();p.add_argument('--archive-work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();w=a.archive_work.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
sha=base.sha;read=base.read;save=base.save;need=base.need
models=base.models(w);config=read(w/'weights/config.json');vocab=w/'weights/vocab.txt'
need(sha(vocab)=='07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3','vocab')
freeze=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),models=models,source=sha(Path(__file__)),model_source=sha(R/'experiments/training_grouped_student_archive_v1/model_definition.py'),dataset_revision='e6281661ce1c48d982bc483cf8a173c1bbeb5d31',dataset_sha256='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da',test_rows=25000,max_length=64,content_tokens=62,text_processing='raw review text; standard uncased BERT tokenizer; right truncation',batch_size=128,threads=2,policy='All 30, no selection, no retraining, no threshold tuning, no ensemble',metric='per-model accuracy; equal-weight average across ten models per treatment; not independent repeated examples',scope='SST-to-IMDb domain transfer; IMDb test was used in earlier project research; not fresh project-level confirmation')
save(out/'freeze.json',freeze)
file=out/'test-00000-of-00001.parquet';need(sha(file)==freeze['dataset_sha256'],'dataset hash')
d=pq.read_table(file).to_pydict();texts=d['text'];y=np.asarray(d['label'],dtype=np.int64);need(len(texts)==len(y)==25000 and int(y.sum())==12500,'dataset inventory')
tok=BertTokenizerFast(vocab_file=str(vocab),do_lower_case=True)
encoded=tok(texts,truncation=True,max_length=64,padding=False,return_attention_mask=False)['input_ids'];np.save(out/'labels.npy',y)
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
md=load_module('student',R/'experiments/training_grouped_student_archive_v1/model_definition.py');(out/'predictions').mkdir();results=[]
for name,identity in sorted(models.items()):
    start=time.monotonic();model=md.Student(**config['arch']);model.load_state_dict(load_file(str(w/'weights/weights'/(name+'.safetensors'))),strict=True);model.eval();z=[]
    with torch.inference_mode():
        for off in range(0,len(encoded),128):
            batch=encoded[off:off+128];width=max(map(len,batch));ids=torch.tensor([s+[0]*(width-len(s)) for s in batch]);mask=ids!=0;z.append(model(ids,mask).numpy())
    logits=np.concatenate(z);need(np.isfinite(logits).all(),'finite');pred=logits.argmax(1);correct=int((pred==y).sum());cost=np.logaddexp(0.,(1-2*y)*(logits[:,1].astype('f8')-logits[:,0]))
    # Independent scalar argmax/count check, with ties negative.
    count=sum(int(float(b)>float(aa))==int(target) for (aa,b),target in zip(logits,y));need(count==correct,'independent count')
    file=out/'predictions'/(name+'.npy');np.save(file,logits)
    row=dict(arm=name,model=identity,correct=correct,n=len(y),accuracy=correct/len(y),cross_entropy=float(cost.mean()),seconds=time.monotonic()-start,logits_sha256=sha(file));save(out/(name+'.json'),row);results.append(row);print(json.dumps(row),flush=True)
summary={}
for mode in ('aligned','rotated','uniform'):
    rows=[r for r in results if r['arm'].endswith('-'+mode)];need(len(rows)==10,'treatment count');summary[mode]=dict(models=10,mean_accuracy=sum(r['accuracy'] for r in rows)/10,min_accuracy=min(r['accuracy'] for r in rows),max_accuracy=max(r['accuracy'] for r in rows))
save(out/'report.json',dict(freeze_sha256=sha(out/'freeze.json'),arms=results,summary=summary,completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));print('COMPLETE',json.dumps(summary),flush=True)

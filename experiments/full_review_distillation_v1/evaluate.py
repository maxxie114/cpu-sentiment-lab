"""One final official IMDb evaluation, only after both students are frozen."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from array import array
from collections import defaultdict
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import BertTokenizerFast
from model import ReviewTransformer
from data import ROOT,read,save,sha
from train import evaluate as inference
from cpu_sentiment.research_imdb import cleaned,key,metrics,score_model

class TestCorpus:
    def __init__(self,texts,y,vocab):
        self.y=y;tok=BertTokenizerFast(vocab_file=str(vocab),do_lower_case=True,model_max_length=1000000);flat=array('i');offsets=[0]
        for start in range(0,len(texts),128):
            for ids in tok([cleaned(t) for t in texts[start:start+128]],add_special_tokens=False,truncation=False)['input_ids']:flat.extend(ids or [100]);offsets.append(len(flat))
        self.tokens=np.asarray(flat,dtype='<i4');self.offsets=np.asarray(offsets,dtype='<i8');self.chunks=np.maximum(1,(np.diff(self.offsets)+125)//126)
    def sequence(self,i):return self.tokens[self.offsets[i]:self.offsets[i+1]]

def main(w,test):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    frozen=read(w/'training-freeze.json');nominated=read(w/'nomination.json');assert nominated['training_freeze_sha256']==sha(w/'training-freeze.json')
    for name,h in frozen['sources'].items():assert sha(Path(__file__).parent/name)==h,'source changed: '+name
    for arm,z in nominated['models'].items():assert sha(w/z['file'])==z['best']['weights_sha256']
    assert sha(test)=='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
    if (w/'test-report.json').exists():print('Final report already exists; no repeat inference.');return
    marker=w/'test-start.json'
    with marker.open('x') as f:json.dump(dict(nomination_sha256=sha(w/'nomination.json'),test_sha256=sha(test),time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f)
    t=pq.read_table(test).to_pydict();texts=t['text'];y=np.array(t['label'],dtype='i1');assert len(texts)==25000 and int(y.sum())==12500
    device='cuda' if torch.cuda.is_available() else 'cpu';assert device==read(w/'hardware.json')['device']
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
    corpus=TestCorpus(texts,y,w/'dataset/vocab.txt');out=w/'test-predictions';out.mkdir(exist_ok=True);reports={};predictions={}
    for arm,z in nominated['models'].items():
        m=ReviewTransformer(**frozen['arch']).to(device);m.load_state_dict(load_file(str(w/z['file'])),strict=True)
        _,scores=inference(m,corpus,list(range(25000)),device,frozen['chunk_budget']);reports[arm]=metrics(y,scores);predictions[arm]=scores>0;np.save(out/(arm+'.npy'),scores);print(arm,json.dumps(reports[arm]),flush=True);del m
        if device=='cuda':torch.cuda.empty_cache()
    teacher=[]
    for start in range(0,25000,512):teacher.extend(score_model(w/'teacher',texts[start:start+512]).tolist())
    teacher=np.asarray(teacher);reports['classical_teacher']=metrics(y,teacher);assert reports['classical_teacher']['correct']==22993,'Original teacher official score failed reproduction'
    predictions['classical_teacher']=teacher>0;np.save(out/'classical_teacher.npy',teacher)
    original=pq.read_table(w/'data/train-00000-of-00001.parquet',columns=['text'])['text'].to_pylist();known={key(t) for t in original};clean=np.array([key(t) not in known for t in texts])
    filtered={name:metrics(y[clean],np.load(out/(name+'.npy'))[clean]) for name in reports}
    groups=defaultdict(list)
    for i,text in enumerate(texts):groups[key(text)].append(i)
    parts=list(groups.values());deltas={};rng=np.random.default_rng(20261229)
    sizes=np.array([len(p) for p in parts]);panel=np.array([[sum(int(predictions['distilled'][i]==y[i])-int(predictions[other][i]==y[i]) for i in p) for other in ('gold_replay','classical_teacher')] for p in parts])
    draws=[]
    for start in range(0,2000,20):
        ix=rng.integers(0,len(parts),size=(20,len(parts)));draws.append(panel[ix].sum(1)/sizes[ix].sum(1)[:,None])
    draws=np.concatenate(draws)
    for j,other in enumerate(('gold_replay','classical_teacher')):
        delta=(reports['distilled']['correct']-reports[other]['correct'])/25000;deltas['distilled_minus_'+other]=dict(delta=delta,group_bootstrap_95=np.quantile(draws[:,j],[.025,.975]).tolist(),groups=len(parts),draws=2000)
    result=dict(official_test=reports,no_exact_original_train_overlap=filtered,comparisons=deltas,nomination_sha256=sha(w/'nomination.json'),predictions={p.name:sha(p) for p in out.glob('*.npy')},
        sample_count=25000,known_original_train_overlap=int((~clean).sum()),all_review_tokens_retained=True,test_reused_in_project=True,teacher_preexisting_overlap_disclosed=True)
    save(w/'test-report.json',result);print('FINAL EVALUATION COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--test',type=Path,required=True);a=p.parse_args();main(a.work,a.test)

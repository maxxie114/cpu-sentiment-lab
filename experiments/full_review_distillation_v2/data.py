"""Frozen review corpus and classical teacher probabilities. No test-label reader."""
import argparse
from array import array
from collections import defaultdict, Counter
import hashlib, heapq, json, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
from transformers import BertTokenizerFast
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from cpu_sentiment.research_imdb import cleaned, key, read_train, split_groups, vec_for, weight, metrics

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def save(p, value):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n'); tmp.replace(p)

class Deduper:
    """Exact normalized equality plus approximate 5-word-shingle near duplicates.
    Bottom-64 sketch; 8 minimum buckets propose candidates; sketch Jaccard >= .90.
    This is an approximate filter, not proof against every paraphrase.
    """
    def __init__(self): self.exact=set(); self.sketches=[]; self.index=defaultdict(list)
    @staticmethod
    def sketch(text):
        words=cleaned(text).split()
        if len(words)<10: return frozenset()
        values={int.from_bytes(hashlib.blake2b(' '.join(words[i:i+5]).encode(),digest_size=8).digest(),'little') for i in range(len(words)-4)}
        return frozenset(heapq.nsmallest(64,values))
    @staticmethod
    def signatures(s):
        return [(b,min(v for v in s if v%8==b)) for b in range(8) if any(v%8==b for v in s)]
    def check(self,text,add=False):
        k=key(text)
        if k in self.exact:return 'exact'
        s=self.sketch(text);sig=self.signatures(s);candidates={i for t in sig for i in self.index.get(t,())}
        for i in candidates:
            other=self.sketches[i]
            if len(s&other)/len(s|other)>=.90:return 'near'
        if add:
            self.exact.add(k);n=len(self.sketches);self.sketches.append(s)
            for t in sig:self.index[t].append(n)
        return None

def prepare(w,test):
    if (w/'dataset/ready.json').exists(): raise RuntimeError('Dataset already prepared; verify and reuse rather than overwrite')
    out=w/'dataset';out.mkdir(exist_ok=True)
    texts,y=read_train(w/'data/train-00000-of-00001.parquet')
    cfg=read(ROOT/'configs/research-imdb-v1.json');fi,vi,original=split_groups(texts,y,cfg)
    assert (len(fi),len(vi))==(21902,3098)
    assert sha(test)=='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
    # Text-only read for contamination screening. Labels are not loaded here.
    excluded=Deduper()
    for text in pq.read_table(test,columns=['text'])['text'].to_pylist():excluded.check(text,True)
    counts=Counter();dev=[]
    for i in vi:
        reason=excluded.check(texts[i],True)
        if reason:counts['dev_excluded_'+reason]+=1
        else:dev.append(int(i))
    fit=[]
    for i in fi:
        reason=excluded.check(texts[i],True)
        if reason:counts['fit_excluded_'+reason]+=1
        else:fit.append(int(i))
    print('Gold membership',len(fit),len(dev),dict(counts),flush=True)
    pool_file=w/'data/unsupervised-00000-of-00001.parquet'
    assert sha(pool_file)=='74d14fbfcbb39fb7d299c38ca9f0ae6d231bf97108da85d620027ba437b6d52e'
    table=pq.read_table(pool_file);assert table.num_rows==50000 and table['label'].unique().to_pylist()==[-1]
    pool=[]
    # Fixed hash order makes the 5k and 20k slices nested, without confidence selection.
    raw=table['text'].to_pylist();order=sorted(range(len(raw)),key=lambda i:hashlib.sha256(('full-review-kd-v1:'+key(raw[i])).encode()).digest())
    for n,i in enumerate(order):
        reason=excluded.check(raw[i],True)
        if reason:counts['pool_excluded_'+reason]+=1
        else:pool.append(cleaned(raw[i]))
        if n%10000==0:print('Deduplicated pool',n,'retained',len(pool),flush=True)
    del excluded,table,raw
    teacher=w/'teacher';freeze=read(teacher/'freeze.json')
    for name,h in freeze['models']['classical']['sha256'].items():assert sha(teacher/name)==h
    meta=read(teacher/'model.json');vector=vec_for(meta['view'],vocab=read(teacher/'vocab.json'))
    z=np.load(teacher/'weights.npz',allow_pickle=False)
    def score(rows):
        result=[]
        for start in range(0,len(rows),512):
            x=weight(vector.transform([cleaned(t) for t in rows[start:start+512]]),z['scales'],meta['mode']);result.extend((x@z['coef']+z['bias']).ravel().tolist())
        return np.asarray(result,dtype=np.float64)
    original_scores=score([texts[i] for i in vi]);assert metrics(y[vi],original_scores)['correct']==2881,'teacher reproduction failed'
    dev_scores=score([texts[i] for i in dev]);pseudo=score(pool)
    # Only gold fit + unlabeled pool are in the training side. Dev has its own ID range.
    alltext=[cleaned(texts[i]) for i in fit]+pool+[cleaned(texts[i]) for i in dev]
    nf,npool,nd=len(fit),len(pool),len(dev);labels=np.r_[y[fit],np.full(npool,-1),y[dev]].astype('i1')
    targets=np.r_[y[fit],expit(pseudo),y[dev]].astype('f4')
    vocab=w.parent/'final-evaluation-2026-12-27/weights/vocab.txt'
    assert sha(vocab)=='07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
    (out/'vocab.txt').write_bytes(vocab.read_bytes());tok=BertTokenizerFast(vocab_file=str(vocab),do_lower_case=True,model_max_length=1000000)
    flat=array('i');offsets=[0];content_hashes=[]
    for start in range(0,len(alltext),128):
        encoded=tok(alltext[start:start+128],add_special_tokens=False,truncation=False,padding=False)['input_ids']
        for text,ids in zip(alltext[start:start+128],encoded):flat.extend(ids or [100]);offsets.append(len(flat));content_hashes.append(key(text))
    np.save(out/'tokens.npy',np.asarray(flat,dtype='<i4'));np.save(out/'offsets.npy',np.asarray(offsets,dtype='<i8'));np.save(out/'targets.npy',targets);np.save(out/'labels.npy',labels)
    np.save(out/'teacher-dev.npy',dev_scores);np.save(out/'teacher-pool-logits.npy',pseudo)
    save(out/'private-text-keys.json',content_hashes)
    save(out/'private-gold-indices.json',dict(fit=fit,dev=dev))
    lengths=np.diff(offsets)
    report=dict(gold_fit=nf,pool=npool,dev=nd,total=len(alltext),original_split=original,exclusions=dict(counts),pool_requested=50000,pool_used=npool,
        teacher_original_dev=metrics(y[vi],original_scores),teacher_filtered_dev=metrics(y[dev],dev_scores),teacher_files=freeze['models']['classical']['sha256'],
        token_count=int(len(flat)),max_tokens=int(lengths.max()),mean_tokens=float(lengths.mean()),pool_positive_fraction=float((pseudo>0).mean()),
        pool_soft_target_mean=float(expit(pseudo).mean()),split=dict(gold=[0,nf],pool=[nf,nf+npool],dev=[nf+npool,len(alltext)]),
        source_sha256=sha(Path(__file__)),test_labels_loaded=False,near_dedup='approximate bottom-64 5-word shingles, 8 candidate buckets, Jaccard >=0.90')
    save(out/'audit.json',report)
    save(out/'ready.json',dict(files={p.name:sha(p) for p in out.iterdir() if p.is_file()},created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--test-text-only',type=Path,required=True);a=p.parse_args();prepare(a.work,a.test_text_only)

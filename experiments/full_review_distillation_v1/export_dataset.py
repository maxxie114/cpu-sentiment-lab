"""Export retained pseudo-labeled reviews privately; never stage raw reviews in git."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from data import read,cleaned,key,sha

def main(w):
    audit=read(w/'dataset/audit.json');keys=read(w/'dataset/private-text-keys.json');a,b=audit['split']['pool'];wanted=set(keys[a:b]);rows={}
    for text in pq.read_table(w/'data/unsupervised-00000-of-00001.parquet',columns=['text'])['text'].to_pylist():
        k=key(text)
        if k in wanted:rows.setdefault(k,cleaned(text))
    assert set(rows)==wanted and len(wanted)==b-a
    prob=np.load(w/'dataset/targets.npy');path=w/'pseudo_reviews.jsonl.gz'
    with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
        for i in range(a,b):
            row=dict(review_sha256=keys[i],text=rows[keys[i]],teacher_positive_probability=float(prob[i]),teacher_hard_label=int(prob[i]>=.5),teacher='word-nbneg-c8')
            stream.write((json.dumps(row,ensure_ascii=False)+'\n').encode())
    print(json.dumps(dict(rows=b-a,sha256=sha(path),bytes=path.stat().st_size,path=str(path))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);main(p.parse_args().work)

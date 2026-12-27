"""CPU, read-only training-cache diagnostics. No inference, no review text.

Use with the original pre-fit manifest. No edited row is assigned a label.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

PINS={'teacher':'7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa',
      'student':'48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a',
      'manifest':'c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a',
      'lock':'a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'}


def require(ok,why):
    if not ok:raise ValueError(why)


def verify(p,expected):
    require(p.is_file() and not p.is_symlink(),'missing input or symlink')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    require(h.hexdigest()==expected,'digest mismatch: '+p.name)
    return p


def counts(tensors):
    sizes={k:math.prod(v['shape']) for k,v in tensors.items() if k!='__metadata__'}
    emb=sum(v for k,v in sizes.items() if k.endswith(('word_embeddings.weight','tokens.weight')))
    blocks=sum(v for k,v in sizes.items() if k.startswith(('layers.','distilbert.transformer.layer.')))
    total=sum(sizes.values());require(0<emb+blocks<=total and emb>0 and blocks>0,'architecture groups')
    return dict(total=total,word_embeddings=emb,encoder_blocks=blocks,other=total-blocks-emb,
                word_embedding_percent=100*emb/total)


def architecture(p,pin):
    with verify(p,pin).open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0];require(0<size<2**20,'header size')
        return counts(json.loads(f.read(size)))


def stat(margin,y=None):
    m=np.asarray(margin,dtype=np.float64);require(m.ndim==1 and len(m)>0 and np.isfinite(m).all(),'bad margins')
    positive=m>0;clipped=np.abs(m)>5;bounded=np.clip(m,-5,5)
    p=1/(1+np.exp(-bounded/2.5));full=1/(1+np.exp(-m/2.5))
    d=dict(n=len(m),above_cap=int(clipped.sum()),above_cap_pct=100*float(clipped.mean()),
           at_cap_or_above=int((abs(m)>=5).sum()),to_negative_boundary=int((m<=-5).sum()),
           to_positive_boundary=int((m>=5).sum()),median_abs_margin=float(np.median(abs(m))),
           p95_abs_margin=float(np.quantile(abs(m),.95)),mean_abs_cap_change_in_soft_p=float(np.mean(abs(full-p))))
    if y is not None:
        y=np.asarray(y);require(y.dtype.kind in 'iu' and y.shape==m.shape and np.isin(y,[0,1]).all(),'bad labels')
        mismatched=(positive!=y);d.update(teacher_gold_disagreement=int(mismatched.sum()),
              above_cap_agree_gold=int((clipped&~mismatched).sum()),above_cap_disagree_gold=int((clipped&mismatched).sum()))
    return d


def diagnostic(folder,teacher,student):
    read=lambda p,h:json.loads(verify(p,h).read_bytes())
    meta=read(folder/'manifest.json',PINS['manifest']);require(meta['lock']==PINS['lock'],'cache lock')
    lock=read(folder/'lock.json',PINS['lock']);require(lock['assets']['model.safetensors']==PINS['teacher'],'teacher mismatch')
    def array(root,record,name):
        return np.load(verify(root/(name+'.npy'),record['arrays'][name]),allow_pickle=False,mmap_mode='r')
    base=folder/'base';r=read(base/'record.json',meta['base']);require(r['identity']['cache']==meta['lock'],'base binding')
    gold=array(base,r,'gold');roots=array(base,r,'root_ix');source=array(base,r,'source_ix');lengths=array(base,r,'lengths')
    require(len(gold)==66215 and len(roots)==6047 and len(source)==8534 and len(lengths)==74749,'split sizes')
    require(all(len(set(k))==len(k) and min(k)>=0 and max(k)<len(gold) for k in (roots,source)),'bad index')
    total=[];end=0
    for j,h in enumerate(meta['parts']):
        part=folder/f'part-{j:03d}';rec=read(part/'record.json',h);a=array(part,rec,'logits');ident=rec['identity']
        require(ident['cache']==meta['lock'] and ident['begin']==end and ident['end']==end+len(a) and a.shape==(len(a),2) and a.dtype==np.float32,'wrong shard')
        total.append(a[:,1]-a[:,0]);end+=len(a)
    require(end==74749 and len(total)==37,'wrong totals')
    m=np.concatenate(total);real=m[:len(gold)];edited=m[len(gold):];orig=real[source]
    cap=lambda x:np.clip(x,-5,5)
    oth=np.ones(len(gold),dtype=bool);oth[roots]=False
    return dict(pins=PINS,teacher=architecture(teacher,PINS['teacher']),student=architecture(student,PINS['student']),
                expanded=stat(real,gold),roots=stat(real[roots],gold[roots]),other_primary=stat(real[oth],gold[oth]),
                edit_sources=stat(orig,gold[source]),edits=stat(edited),
                same_sign=int(((orig>0)==(edited>0)).sum()),equal_raw_margins=int((orig==edited).sum()),
                equal_capped_margins=int((cap(orig)==cap(edited)).sum()),
                clipped_boundary_probability=1/(1+math.exp(-5/2.5)),
                full_length_clean_rows=int((lengths[:len(gold)]==64).sum()),
                notes='Train only. Teacher disagreement is not a validation error rate. Length 64 includes exactly full and truncated sequences.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','teacher','student','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();rec=diagnostic(a.cache,a.teacher,a.student)
    with a.out.open('x') as f:json.dump(rec,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in rec.items() if k not in ('pins','notes')},indent=2))

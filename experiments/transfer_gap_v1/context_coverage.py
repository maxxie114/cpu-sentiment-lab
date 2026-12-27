"""Model-free lexical context exposure. Not an error analysis or literal OOV rate."""
from pathlib import Path
import json
import argparse
import numpy as np
from lengths import PINS as DEV
from signal_audit import verify,require,PINS


def coverage(train_count,dev):
    counts=np.asarray(train_count)
    require(counts.ndim==1 and counts.min()>=0 and len(dev)>0,'invalid counts')
    require(all(len(x)>2 and x[0]==101 and x[-1]==102 and all(0<=t<len(counts) for t in x) for x in dev),'token range')
    content=[s[1:-1] for s in dev]
    all_ids=np.array([x for row in content for x in row],dtype=np.int64);unique=np.unique(all_ids)
    return dict(train_context_types=int((counts>0).sum()),dev_types=len(unique),dev_token_occurrences=len(all_ids),
                dev_unk_occurrences=int((all_ids==100).sum()),dev_types_without_train_context=int((counts[unique]==0).sum()),
                dev_token_occurrences_without_train_context=int((counts[all_ids]==0).sum()),
                rows_with_context_unseen_piece=sum(any(counts[x]==0 for x in row) for row in content),
                rows_with_piece_seen_at_most_five_times=sum(any(counts[x]<=5 for x in row) for row in content))


def audit(sst,teacher,cache):
    from transformers import BertTokenizerFast
    vocab=verify(teacher/'vocab.txt',DEV['vocab.txt'])
    p=verify(sst/'stsa.binary.dev',DEV['stsa.binary.dev']);text=[row.split(maxsplit=1)[1] for row in p.read_text().splitlines()]
    tok=BertTokenizerFast(vocab_file=str(vocab),do_lower_case=True,strip_accents=None,model_max_length=64)
    dev=tok(text,truncation=False,padding=False,return_attention_mask=False)['input_ids']
    require(len(dev)==872 and max(map(len,dev))<=64,'unmatched dev lengths')
    manifest=json.loads(verify(cache/'manifest.json',PINS['manifest']).read_bytes());base=cache/'base'
    meta=json.loads(verify(base/'record.json',manifest['base']).read_bytes());require(meta['identity']['cache']==PINS['lock'],'asset identity')
    x=np.load(verify(base/'tokens.npy',meta['arrays']['tokens']),allow_pickle=False,mmap_mode='r')
    require(x.shape==(74749,64) and x.max()<30522 and x.min()>=0,'token layout')
    def calc(a):
        freq=np.bincount(a.ravel(),minlength=30522);freq[[0,101,102]]=0
        return coverage(freq,dev)
    return dict(clean=calc(x[:66215]),clean_plus_all_edits=calc(x),
                note='Counts occurrences in the unique ordered input roster, including punctuation, excluding CLS/SEP/padding. No frequency weighting by pass. The lexical objective can still sample context-unseen IDs. This is not evidence about teacher pretraining exposures, seed201 data, or errors.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('sst','teacher','cache','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();v=audit(a.sst,a.teacher,a.cache)
    with a.out.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(v,indent=2))

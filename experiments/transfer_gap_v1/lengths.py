"""Model-free, class-blind length check. No forward pass or prediction input.
Reads only the two pinned development files and three local tokenizer assets.
The fine mirror uses the neutral indicator only to reproduce binary membership.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

PINS={'stsa.binary.dev':'02fedc82855dbdcabe82c65ed1af6c6570788eaac51073cdb35ee8c7784426d1',
      'stsa.fine.dev':'b2f76c62b960f9fda5c6d751edb125abab4f878eb94a8754239b7f4af647f4c3',
      'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
      'config.json':'582122c8f414793d131e10022ce9ba04e3811a9da6389137ee2f18665b4f4d15',
      'tokenizer_config.json':'5ab9097b4149371c5fd52b2d6e26cb6f9c07c0d19fcfdda895b1adad6b57c3e0'}


def require(ok,why):
    if not ok:raise ValueError(why)


def bound(a,b):
    require(len(a)==len(b)>0,'alignment')
    changes=sum(x!=y for x,y in zip(a,b))
    return {'changed_inputs':changes,'direct_max_pp':100*changes/len(a)}


def run(data,teacher):
    from transformers import AutoTokenizer, BertTokenizerFast
    for name,h in PINS.items():
        p=(data if name.endswith('.dev') else teacher)/name
        require(not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h,'asset mismatch')
    binary=[v.split(maxsplit=1)[1] for v in (data/'stsa.binary.dev').read_text().splitlines()]
    fine=[v.split(maxsplit=1)[1] for v in (data/'stsa.fine.dev').read_text().splitlines() if v.split(maxsplit=1)[0]!='2']
    require(len(binary)==len(fine)==872,'unexpected dev sizes')
    t=AutoTokenizer.from_pretrained(teacher,local_files_only=True,trust_remote_code=False,use_fast=True)
    s=BertTokenizerFast(vocab_file=str(teacher/'vocab.txt'),do_lower_case=True,strip_accents=None,model_max_length=64)
    def tok(tokenizer,rows,cap=None):
        kw=dict(truncation=cap is not None,padding=False,return_attention_mask=False,add_special_tokens=True)
        if cap is not None:kw['max_length']=cap
        return tokenizer(rows,**kw)['input_ids']
    full=tok(t,fine);same=Counter(map(tuple,full))==Counter(map(tuple,tok(t,binary)))
    a=tok(t,fine,128);b=tok(t,fine,64);c=tok(s,fine,64)
    require(b==c,'teacher and student tokenizer mismatch at cap 64')
    lengths=sorted(map(len,full));n=len(full)
    return dict(rows=n,includes_cls_sep=True,uncapped_max=lengths[-1],p95_nearest_rank=lengths[math.ceil(.95*n)-1],
                over64=sum(x>64 for x in lengths),over128=sum(x>128 for x in lengths),
                teacher128_vs_teacher64=bound(a,b),teacher64_vs_student64=bound(b,c),
                binary_mirror_same_uncapped_token_multiset=same,teacher128_vs_student64=bound(a,c),
                teacher_tokenizer=t.__class__.__name__,student_tokenizer=s.__class__.__name__,
                scope='Same fixed classifier using unchanged per-row behavior on identical inputs. No bound on retraining, architecture or batch numerics.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','teacher','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=run(a.data,a.teacher)
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(result,indent=2))

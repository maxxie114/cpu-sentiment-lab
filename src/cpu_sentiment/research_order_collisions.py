"""Exact train-only conflicts under ordered and bag-of-token representations."""
import argparse
from collections import defaultdict
from pathlib import Path

from .kd_cache import teacher_tokens
from .repr_data import inputs
from .repr_model import read_tokenizer
from .scratch_plus import hashes
from .util import cpu,get_json,put_json


def count(seq,y,bag):
    out=defaultdict(lambda:[0,0]); exact=defaultdict(set)
    for x,c in zip(seq,y):
        t=tuple(x);r=tuple(sorted(x)) if bag else t;out[r][c]+=1
        exact[r].add(t)
    collisions=[r for r,(n,p) in out.items() if n and p]
    return dict(total_rows=len(y),groups=len(out),conflicting_groups=len(collisions),
        conflicting_rows=sum(sum(out[r]) for r in collisions),minimum_train_errors=sum(min(out[r]) for r in collisions),
        conflicting_groups_with_multiple_token_orders=sum(len(exact[r])>1 for r in collisions))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('data','base','out'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--base-config',type=Path,default=Path('configs/research-sst-local-order-v1.json'))
    a=p.parse_args();cpu(1)
    if any('test' in p.name.lower() for p in a.data.rglob('*') if p.is_file()):raise ValueError('No test material permitted')
    if hashes(a.base)!=get_json(a.base_config)['base_model']:raise ValueError('Wrong tokenizer bundle')
    expanded,roots,internal,_,_,_=inputs(a.data,get_json(a.prior_config));tok=read_tokenizer(a.base)
    result={}
    for n,rows in [('training-roots',roots),('expanded-training',expanded)]:
        y=[r.label for r in rows];seq=teacher_tokens(tok, rows, 64)
        result[n]=dict(ordered=count(seq,y,False),bag=count(seq,y,True))
    out=dict(note='Train-only empirical conflicts after tokenizer normalization and 64-token truncation. Counts are lower bounds on training mistakes for a deterministic classifier of each representation, not an irreducible test error or proof that word order causes a label change.',test_opened=False,views=result)
    put_json(a.out,out);print(out)


if __name__=='__main__':main()

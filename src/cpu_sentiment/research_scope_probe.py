"""Authored synthetic contrast probe, NOT observed SST/IMDb/Yelp data.

Lock before scoring any new development predictions. This probe cannot nominate
an arm. All generated inputs are explicitly artificial, not dataset examples.
"""
import argparse
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import torch

from .data import Row,sha256
from .model import load_bundle
from .research_local_order import encode,predict
from .scratch_plus import hashes
from .util import cpu,get_json,put_json

# Explicit semantic target in every block: sentiment toward the film as a whole.
# `foil` is attached to a different referent, to a rejected description, or to
# an initial expectation. No adjectives are added or removed in a swap.
TEMPLATES = (
    ('referent_foil_first','The trailer was {foil}, but the film was {target}.'),
    ('referent_target_first','The film was {target}, although the trailer was {foil}.'),
    ('referent_foil_first','I found the poster {foil}; I found the movie itself {target}.'),
    ('referent_target_first','I found the movie itself {target}; I found the poster {foil}.'),
    ('negation_foil_first','The film was not {foil}. It was {target}.'),
    ('negation_target_first','The film was {target}, not {foil}.'),
    ('expectation_foil_first','I expected the film to be {foil}, but it was actually {target}.'),
    ('expectation_target_first','The movie was actually {target}, although I expected it to be {foil}.'),
)
ADJECTIVES = (
    ('excellent','terrible'),('enjoyable','unwatchable'),('delightful','dreadful'),
    ('compelling','boring'),('charming','irritating'),('impressive','disappointing'),
    ('riveting','tedious'),('superb','awful'),('entertaining','lifeless'),
    ('wonderful','miserable'),('fantastic','horrible'),('captivating','forgettable'),
)


def spell(text):
    return sorted(re.findall(r"[a-z]+",text.lower()))


def generated():
    rows=[]; pair_info=[]
    for t,(family,fmt) in enumerate(TEMPLATES):
        for k,(pos,neg) in enumerate(ADJECTIVES):
            a,b=fmt.format(target=pos,foil=neg),fmt.format(target=neg,foil=pos)
            if a==b or spell(a)!=spell(b):raise ValueError('Synthetic pair must keep exact word multiset')
            ids=(len(rows),len(rows)+1)
            rows.extend([Row(f'{t}-{k}-p',a,1),Row(f'{t}-{k}-n',b,0)])
            pair_info.append((t,k,family,ids))
    return rows,pair_info


def specification():
    rows,_=generated()
    return dict(source_sha256=sha256(Path(__file__)),probe_sha256=hashlib.sha256(json.dumps([(r.text,r.label) for r in rows]).encode()).hexdigest(),
        pairs=len(rows)//2,provenance='New deterministic authored synthetic sentence pairs; no examples read from a corpus or test; target is the film.',
        selection='No use for nomination, training, tuning or production promotion. Compare locked SST-dev arm and seed nomination with incumbent only.',
        limitations='Pairs share templates and adjectives, no population accuracy estimate; language is deliberately controlled and not independently human annotated.')


def summarize(z,pair_info):
    margin=z[:,1]-z[:,0]
    def subset(ps):
        wins=[(float(margin[i])>0,float(margin[j])<0,float(margin[i])>float(margin[j])) for _,_,_,(i,j) in ps]
        return dict(pairs=len(ps),both_correct=sum(a and b for a,b,_ in wins),single_correct=sum(a+b for a,b,_ in wins),
                    orientation_correct=sum(c for _,_,c in wins))
    return dict(overall=subset(pair_info),by_frame={f:subset([p for p in pair_info if p[2]==f]) for f in sorted({p[2] for p in pair_info})})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['lock','score'])
    p.add_argument('--order-out',type=Path,required=True);p.add_argument('--base',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);spec=a.out/'lock.json'
    if a.phase=='lock':
        if spec.exists() or (a.order_out/'dev-opened.json').exists():raise ValueError('Probe lock must precede dev scoring and is write-once')
        put_json(spec,specification()); print(specification()); return
    if get_json(spec)!=specification():raise ValueError('Probe definition modified')
    if (a.out/'report.json').exists():raise ValueError('Probe already scored; do not repeat')
    freeze=a.order_out/'freeze.json'; f=get_json(freeze); n=f['nomination']
    incumbent=get_json(a.order_out/'lock.json')['initial']
    if a.base is None or hashes(a.base)!=incumbent:raise ValueError('Wrong incumbent bundle')
    chosen=a.order_out/f"{n['arm']}-{n['seed']}"/'bundle'
    arm=next(x for x in f['arms'] if x['seed']==n['seed'] and x['arm']==n['arm'])
    if hashes(chosen)!=arm['bundle_sha256']:raise ValueError('Nominated branch weights were modified')
    cpu(1); rows,ps=generated();result={}
    for name,path in [('incumbent',a.base),('nominated',chosen)]:
        m,tok,meta=load_bundle(path); z=predict(m,encode(tok,rows,meta['max_len']),64)
        result[name]=summarize(z,ps)
    put_json(a.out/'report.json',dict(lock=specification(),freeze_sha256=sha256(freeze),nomination=n,metrics=result,corpus_tests_opened=False))
    print(result)


if __name__=='__main__':main()

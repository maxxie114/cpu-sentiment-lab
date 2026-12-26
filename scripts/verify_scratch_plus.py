#!/usr/bin/env python3
"""Reload the frozen bundle and reproduce dev, with aggregate-only diagnostics."""
import argparse
from pathlib import Path
import re

import torch

from cpu_sentiment.data import load_split, sha256
from cpu_sentiment.model import load_bundle, words
from cpu_sentiment.scratch_plus import assess, batches, encode, tensor_batch
from cpu_sentiment.util import cpu, get_json, put_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    cpu(2)
    f=get_json(a.run/'freeze.json')
    sel=f['selection']; bundle=Path(sel['bundle'])
    assert {p.name:sha256(p) for p in bundle.iterdir()}==f['bundle_sha256']
    model,vocab,meta=load_bundle(bundle)
    dev=load_split(a.data/'sst','dev')
    rows=encode(dev,vocab,meta['max_len'])
    rec=assess(model,rows,96)
    assert rec==sel['dev'], 'Reloaded development metrics differ'
    cm={}
    with torch.inference_mode():
        for ix in batches(rows,96):
            ids,mask,y=tensor_batch(rows,ix)
            pred=model(ids,mask).argmax(-1).tolist()
            for i, actual, predicted in zip(ix,y.tolist(),pred):
                tok=words(dev[i].text)[:meta['max_len']]
                negation=any(t in {'not','no','never','neither','nor'} or re.search(r"n['’]t$",t) for t in tok)
                contrast=bool({'but','however','although','though','yet'} & set(tok))
                for key in (f'negation_marker:{negation}', f'contrast_marker:{contrast}',f'actual_label:{actual}'):
                    item=cm.setdefault(key,{'rows':0,'errors':0})
                    item['rows']+=1
                    item['errors']+=(actual!=predicted)
    report={'dev_reload_exact':True,'dev':rec,'lexical_probe_slices':cm,
            'note':'Descriptive overlapping cue slices, not semantic or causal error labels; dev was used in selection.'}
    put_json(a.run/'dev-reload.json',report)
    print('Exact dev metric reproduction on reload; aggregate lexical slices saved.')


if __name__=='__main__':
    main()

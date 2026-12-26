"""Optional matched continuation: new train-only IMDb text versus SST text replay."""
import html
from pathlib import Path
import re
import time

import numpy as np

from .data import Row,fetch_files,sha256
from .kd_cache import digest,load_teacher,teacher_tokens,token_spec
from .model import words
from .repr_data import Targets,bind,project_matrix,score,shards
from .scratch_data import key
from .util import get_json,put_json

REV='e6281661ce1c48d982bc483cf8a173c1bbeb5d31'
NAME='unsupervised-00000-of-00001.parquet'
SHA256='74d14fbfcbb39fb7d299c38ca9f0ae6d231bf97108da85d620027ba437b6d52e'
URL=f'https://huggingface.co/datasets/stanfordnlp/imdb/resolve/{REV}/plain_text/'


def choose_snippets(folder,excluded,cfg):
    import pyarrow.parquet as pq
    path=folder/NAME
    if sha256(path)!=SHA256:
        raise ValueError('Expected pinned IMDb unlabeled shard')
    pf=pq.ParquetFile(path)
    if pf.metadata.num_rows!=50000:
        raise ValueError('Unexpected IMDb unlabeled count')
    keyset=set(excluded)
    picked=[]
    count=0
    for batch in pf.iter_batches(columns=['text','label'],batch_size=512):
        for obj in batch.to_pylist():
            ix=count; count+=1
            if obj['label']!=-1:
                raise ValueError('Unexpected labeled review in unlabeled shard')
            cleaned=html.unescape(re.sub(r'<br\s*/?>','\n',obj['text'],flags=re.I))
            choices=[]
            for j,s in enumerate(re.split(r'(?<=[.!?])\s+|\n+',cleaned)):
                s=' '.join(s.split())
                n=len(words(s))
                k=key(s)
                if cfg['min_word_count']<=n<=cfg['max_word_count'] and k not in keyset:
                    choices.append((digest([cfg['sampling_salt'],ix,j]),j,s,k))
            if choices:
                _,j,s,k=min(choices)
                keyset.add(k)
                picked.append((digest([cfg['sampling_salt'],ix]),Row(f'train:imdb-unlabeled:{ix}:{j}',s,0)))
    # Row.label=0 is an unused transport sentinel. Teacher transfer disables hard-label CE.
    return [r for _,r in sorted(picked)[:cfg['max_snippets']]]


def make_aux(a,cfg,acfg,excluded,deadline):
    begin=time.monotonic()
    folder=a.imdb if a.imdb is not None else a.out/'imdb-local'
    fetch_files(folder,URL,{NAME:SHA256})
    rows=choose_snippets(folder,excluded,acfg)
    if len(rows)<acfg['min_snippets']:
        raise ValueError('Too few train-only snippets')
    model,tok=load_teacher(a.teacher)
    spec=token_spec(tok,cfg['max_length'])
    if spec!=get_json(a.out/'features.json')['tokenization']:
        raise ValueError('Auxiliary teacher tokenization differs from locked base')
    projection=project_matrix(model.config.dim,cfg['feature_width'],cfg['projection_seed'])
    seq=teacher_tokens(tok,rows,cfg['max_length'])
    binding=bind(rows,seq,spec,cfg)
    cache=a.out/'aux-features'
    arrays=shards(cache,binding,seq,cfg,lambda s:score(model,tok,s,projection,cfg['teacher_batch'],deadline))
    manifest=get_json(cache/'manifest.json')
    put_json(a.out/'aux-features.json',dict(rows=len(rows),source_revision=REV,source_sha256=SHA256,source_url=URL+NAME,
             elapsed_seconds=time.monotonic()-begin,teacher_shard_seconds=sum(s['seconds'] for s in manifest['shards']),
             manifest_sha256=sha256(cache/'manifest.json'),shards=manifest['shards'],
             row_ids_sha256=digest([r.id for r in rows]),gold_targets=False))
    return [(s,0) for s in seq],Targets(arrays,cfg['shard_rows'],cfg['feature_width'])

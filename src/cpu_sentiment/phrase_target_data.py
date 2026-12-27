"""Model-free selection of binary gold phrases from the locked train-tree triple cohort."""
from collections import Counter,defaultdict
from pathlib import Path

from . import composition_data as triples
from .data import Row,sha256
from .kd_cache import digest
from .repr_data import inputs
from .scratch_data import key
from .util import get_json

TRIPLE_SOURCE='a5a03b87b50b97d28d03dc2406b88c703cecda3618cdecd982c7bc2b8597170f'
TRIPLE_DIGEST='be0641b162b7380ab863f6582fa31c692ec1ca37e159d2198abf82165d0b914a'
SALT='gold-vs-teacher-phrase-v1-20261227'
MAX_PER_CLASS=1024
MIN_PER_CLASS=512


def select(blocks,forbidden_keys=()):
    forbidden=set(forbidden_keys);groups=defaultdict(list)
    for pair in blocks:
      for triple in pair:
        for idx,field in enumerate(('parent','left','right')):
            text=triple[field];grade=int(triple['grades'][idx])
            groups[key(text)].append((triple['root'],field,text,grade))
    available={0:[],1:[]};c=Counter()
    for norm,occ in sorted(groups.items()):
        if norm in forbidden:
            c['root_replay_overlap_groups_excluded']+=1;continue
        kinds={0 if x[3]<2 else 1 if x[3]>2 else 2 for x in occ}
        if len(kinds)!=1 or 2 in kinds:
            c['neutral_or_conflicting_groups_excluded']+=1;continue
        label=next(iter(kinds));rank=lambda x:digest([SALT,'representative',norm,list(x)])
        root,field,text,grade=min(occ,key=rank)
        available[label].append(Row('phrase:'+digest([norm,label])+':'+root+':'+field+':'+str(grade),text,label))
    count=min(MAX_PER_CLASS,len(available[0]),len(available[1]))
    if count<MIN_PER_CLASS:
        return [],dict(feasible=False,available_negative=len(available[0]),available_positive=len(available[1]),
                       minimum_per_class=MIN_PER_CLASS,counters=dict(c))
    result=[]
    for label in (0,1):
        ranked=sorted(available[label],key=lambda r:digest([SALT,'sample',r.id]))[:count]
        result.extend(ranked)
    result.sort(key=lambda r:digest([SALT,'order',r.id]))
    if len({key(r.text) for r in result})!=len(result):raise ValueError('Duplicate normalized phrase')
    return result,dict(feasible=True,selected_negative=count,selected_positive=count,
                       available_negative=len(available[0]),available_positive=len(available[1]),
                       unique_endpoint_groups=len(groups),counters=dict(c),
                       selected_sha256=digest([[r.id,r.text,r.label] for r in result]),
                       note='Conflicts assessed among selected train-triple endpoints, not claimed corpus-wide. Phrase IDs encode train-root ID, endpoint role and original grade for reproducible provenance. No model predictions used; upstream selection uses pretrained WordPiece token-length filtering.')


def prepare(data,base,tree_a,tree_b,prior):
    if sha256(Path(__file__).with_name('composition_data.py'))!=TRIPLE_SOURCE:raise ValueError('Locked triple selection source changed')
    blocks,audit=triples.prepare(data,base,tree_a,tree_b,prior)
    if not audit['feasible'] or audit['blocks_sha256']!=TRIPLE_DIGEST:raise ValueError('Locked source triple cohort changed')
    _,roots,_,_,_,_=inputs(Path(data),get_json(Path(prior)))
    rows,summary=select(blocks,{key(r.text) for r in roots})
    return rows,dict(source_triples=TRIPLE_DIGEST,source_audit_sha256=digest(audit),root_replay_rows=len(roots),**summary,original_test_opened=False)

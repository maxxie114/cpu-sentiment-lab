"""Verify two independently pinned SST train-tree mirrors and audit structural polarity pairs."""
import argparse
from collections import Counter,defaultdict,deque
from dataclasses import dataclass
from pathlib import Path
import re

from .data import sha256
from .kd_cache import digest
from .repr_data import inputs
from .research_ordinal import read_fine_train
from .scratch_data import key
from .util import get_json,put_json


@dataclass(frozen=True)
class Node:
    label:int
    words:tuple
    children:tuple


def parse(line):
    tokens=re.findall(r'\(|\)|[^\s()]+',line); i=0
    def node():
        nonlocal i
        if tokens[i]!='(':raise ValueError('Expected opening tree bracket')
        label=int(tokens[i+1]); i+=2
        if label not in range(5):raise ValueError('Expected label 0..4')
        ch=[]; words=[]
        while tokens[i]!=')':
            if tokens[i]=='(':
                x=node();ch.append(x);words.extend(x.words)
            else: words.append(tokens[i]);i+=1
        i+=1
        if not words:raise ValueError('Empty SST node')
        return Node(label,tuple(words),tuple(ch))
    tree=node()
    if i!=len(tokens):raise ValueError('Trailing SST tree tokens')
    return tree


def polarity(x):return (x>2)-(x<2)


def pairs(tree,cfg):
    result=[]; visited=set()
    def go(parent):
        for child in parent.children:
            if (polarity(child.label)*polarity(parent.label)==-1 and
                cfg['min_child_tokens']<=len(child.words)<len(parent.words)<=cfg['max_parent_tokens']):
                signature=(parent.words,child.words,parent.label,child.label)
                if signature not in visited:
                    visited.add(signature); result.append((parent,child))
            go(child)
    go(tree)
    return sorted(result,key=lambda v:(-abs(v[0].label-v[1].label),len(v[0].words)-len(v[1].words),v[0].words,v[1].words))[:cfg['max_pairs_per_root']]


def prepare(data,a,b,config,prior):
    if list(data.rglob('*.test')):raise ValueError('SST test material prohibited')
    if sha256(a)!=config['sha_a'] or sha256(b)!=config['sha_b']:raise ValueError('Wrong training tree mirror')
    a_rows=a.read_text().splitlines(); b_rows=b.read_text().splitlines()
    if a_rows!=b_rows or len(a_rows)!=8544:raise ValueError('Independent train mirrors do not agree after line-ending normalization')
    fine=read_fine_train(data/'sst'/'stsa.fine.train'); _,_,hold,_,_,_=inputs(data,prior)
    # Include neutral development rows in the exclusion, although the legacy binary scorer never uses them.
    fdev=data/'sst'/'stsa.fine.dev'; from .data import HASHES
    if sha256(fdev)!=HASHES[fdev.name]:raise ValueError('Wrong original dev identity')
    full_dev=[x.split(maxsplit=1)[1] for x in fdev.read_text().splitlines()]
    exclude={key(r.text) for r in hold}|{key(t) for t in full_dev}; root_exclude={r.id for r in hold}
    count=Counter(); pair_rows=[]; root_ids=set();seen=set()
    # The binary/fine mirror orders rows differently. Align without fuzzy matching,
    # retaining the complete text+gold-label multiset including duplicate multiplicities.
    official=defaultdict(deque)
    for i,text,y in fine:official[(key(text),y)].append(i)
    for src in a_rows:
        tr=parse(src); tk=key(' '.join(tr.words)); ids=official[(tk,tr.label)]
        if not ids:count['mismatched_root']+=1;continue
        i=ids.popleft();count['matched_root']+=1
        if i in root_exclude or tk in exclude:count['held_roots_skipped']+=1;continue
        for p,c in pairs(tr,config):
            px=' '.join(p.words);cx=' '.join(c.words);pk=key(px);ck=key(cx)
            if pk in exclude or ck in exclude or pk==ck:count['held_or_identical_pair_skipped']+=1;continue
            k=(pk,ck,p.label,c.label)
            if k in seen:count['duplicate_pair_skipped']+=1;continue
            seen.add(k);root_ids.add(i);pair_rows.append((i,px,cx,p.label,c.label))
    if count['matched_root']<config['min_matched_roots'] or count['mismatched_root'] or any(official.values()):
        raise ValueError(f'Train root content/label multisets differ: {dict(count)}')
    return pair_rows,dict(trees=len(a_rows),counters=dict(count),pairs=len(pair_rows),distinct_root_ids=len(root_ids),
                          polarity_directions=dict(Counter(f'{polarity(p)}→{polarity(c)}' for _,_,_,p,c in pair_rows)),
                          local_pair_sha256=digest(pair_rows),original_test_opened=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','tree-a','tree-b','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-tree-v1.json'));p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'));a=p.parse_args()
    _,audit=prepare(a.data,a.tree_a,a.tree_b,get_json(a.config),get_json(a.prior_config)); put_json(a.out,audit); print(audit)


if __name__=='__main__':main()

"""Pinned SST train-tree triple feasibility; no model scores or test data."""
from collections import Counter, defaultdict, deque
from pathlib import Path

from .data import HASHES, sha256
from .kd_cache import digest
from .model import load_bundle
from .repr_data import inputs
from .research_ordinal import read_fine_train
from .research_tree_audit import parse
from .scratch_data import SHARD, SHARD_SHA, key
from .util import get_json

TREE_HASHES=('d6e3d5039319cd2efef820375f600fc154916b47de10dd07fe5494f7ce0559f7',
             'e2f3f41b0b1e6d4dddc0effe3bfc2d27ed8928079aa9a03d652311614fc5feb7')
BASE_HASHES={'model.json':'dd091810de52da328706db3d1c2b101b9cbb7df338e30c644f75831da0118f3a',
             'model.safetensors':'48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a',
             'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
             'freeze.json':'45a12bda1b9cf3ec94c02edb074a6cc9cdec8c19950f05f56ea7fa3fbfc135bd'}
SALT='tree-triple-v1-20261227'
MIN_TRIPLES=256
MAX_TRIPLES=1024


def validate_inputs(data,base,tree_a,tree_b,prior):
    data=Path(data);base=Path(base);tree_a=Path(tree_a);tree_b=Path(tree_b);prior=Path(prior)
    expected_root=Path('/agent/workspace/recovery/data')
    if data.resolve()!=expected_root.resolve() or data.is_symlink() or expected_root.is_symlink():raise ValueError('Unexpected data root')
    allowed={'sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',SHARD}
    paths=list(data.rglob('*'))
    if any(p.is_symlink() for p in paths) or {str(p.relative_to(data)) for p in paths if p.is_file()}!=allowed:
        raise ValueError('Only exact pinned train/dev data files allowed; no symlinks')
    for n in allowed:
        p=data/n;expect=SHARD_SHA if n==SHARD else HASHES[p.name]
        if sha256(p)!=expect:raise ValueError('Data checksum mismatch: '+n)
    if base.resolve()!=Path('/agent/workspace/recovery/candidate').resolve() or base.is_symlink():raise ValueError('Wrong independent candidate path')
    for n,h in BASE_HASHES.items():
        if (base/n).is_symlink() or sha256(base/n)!=h:raise ValueError('Candidate mismatch: '+n)
    if prior.is_symlink() or sha256(prior)!='c4fd68f81261b63fddae1508b1dc8bf489c6048ee181af3fa1798377b54ecfff':raise ValueError('Prior config mismatch')
    for p,h in zip((tree_a,tree_b),TREE_HASHES):
        if p.is_symlink() or 'test' in p.name.lower() or sha256(p)!=h:raise ValueError('Wrong train tree mirror')


def sample_and_pair(candidates):
    """At most one independently hash-selected eligible triple/root; grade-matched disjoint blocks."""
    per_root=defaultdict(list)
    for t in candidates:per_root[t['root']].append(t)
    chosen=[];seen=set();counts=Counter()
    for root,rows in sorted(per_root.items()):
        rows.sort(key=lambda t:digest([SALT,'candidate',t['root'],t['parent'],t['left'],t['right'],t['grades']]))
        q=rows[0];k=(key(q['parent']),key(q['left']),key(q['right']),tuple(q['grades']))
        if k in seen:counts['duplicate_selected_triples']+=1;continue
        seen.add(k);chosen.append(q)
    strata=defaultdict(list)
    for t in chosen:strata[tuple(t['grades'])].append(t)
    blocks=[]
    for grades,rows in sorted(strata.items()):
        rows.sort(key=lambda t:digest([SALT,'pair',t['root'],t['parent'],t['left'],t['right']]))
        used=set()
        for i,u in enumerate(rows):
            if i in used:continue
            uk={key(u[x]) for x in ('parent','left','right')}
            for j in range(i+1,len(rows)):
                if j in used:continue
                v=rows[j];vk={key(v[x]) for x in ('parent','left','right')}
                if u['root']!=v['root'] and uk.isdisjoint(vk):
                    blocks.append((u,v));used.update((i,j));break
            else:counts['unmatched_after_disjoint_filter']+=1
    blocks.sort(key=lambda b:digest([SALT,'block',b[0]['root'],b[1]['root'],b[0]['grades']]))
    blocks=blocks[:MAX_TRIPLES//2]
    for u,v in blocks:
        if tuple(u['grades'])!=tuple(v['grades']) or u['root']==v['root']:raise ValueError('Invalid matched block')
    return blocks,dict(chosen_roots=len(chosen),candidate_roots=len(per_root),strata=len(strata),
                       triples_selected=2*len(blocks),blocks=len(blocks),counters=dict(counts))


def prepare(data,base,tree_a,tree_b,prior):
    validate_inputs(data,base,tree_a,tree_b,prior)
    ar=Path(tree_a).read_text().splitlines();br=Path(tree_b).read_text().splitlines()
    if ar!=br or len(ar)!=8544:raise ValueError('Train-tree mirrors disagree after line-ending normalization')
    fine=read_fine_train(Path(data)/'sst'/'stsa.fine.train');cfg=get_json(Path(prior))
    _,roots,internal,dev,_,_=inputs(Path(data),cfg)
    allowed_roots={r.id for r in roots};exclude={key(r.text) for r in internal}
    fdev=Path(data)/'sst'/'stsa.fine.dev'
    exclude|={key(line.split(maxsplit=1)[1]) for line in fdev.read_text().splitlines()}
    official=defaultdict(deque)
    for i,text,y in fine:official[(key(text),y)].append(i)
    model,tok,_=load_bundle(Path(base));del model
    lengths={}
    def eligible(text):
        if text not in lengths:lengths[text]=len(tok(text,add_special_tokens=True,truncation=False)['input_ids'])
        return lengths[text]<=64
    candidates=[];counts=Counter()
    for src in ar:
        tree=parse(src);root_key=key(' '.join(tree.words));ids=official[(root_key,tree.label)]
        if not ids:counts['mismatched_roots']+=1;continue
        root=ids.popleft();counts['matched_roots']+=1
        if root not in allowed_roots or root_key in exclude:counts['excluded_root']+=1;continue
        def visit(node):
            if len(node.children)==2:
                left,right=node.children;grades=[node.label,left.label,right.label]
                if 2*grades[0]-grades[1]-grades[2]!=0:
                    texts=[' '.join(v.words) for v in (node,left,right)];keys=[key(t) for t in texts]
                    if len(set(keys))!=3 or any(k in exclude for k in keys):counts['excluded_endpoints']+=1
                    elif not all(eligible(t) for t in texts):counts['truncated_endpoints']+=1
                    else:candidates.append(dict(root=root,parent=texts[0],left=texts[1],right=texts[2],grades=grades))
            for child in node.children:visit(child)
        visit(tree)
    if counts['matched_roots']!=8544 or counts['mismatched_roots'] or any(official.values()):raise ValueError('Train root text/label multiset mismatch')
    blocks,summary=sample_and_pair(candidates)
    strata=Counter(','.join(map(str,b[0]['grades'])) for b in blocks)
    directions=Counter('positive' if 2*b[0]['grades'][0]-sum(b[0]['grades'][1:])>0 else 'negative' for b in blocks)
    report=dict(tree_count=len(ar),root_counters=dict(counts),n_raw_candidates=len(candidates),**summary,
                grade_strata=dict(sorted(strata.items())),direction_counts=dict(directions),
                blocks_sha256=digest(blocks),min_triples=MIN_TRIPLES,max_triples=MAX_TRIPLES,
                feasible=len(blocks)*2>=MIN_TRIPLES,original_test_opened=False,
                note='Only train roots used; historical internal and original dev texts excluded. Phrase grades were originally assigned to isolated phrases.')
    return blocks,report

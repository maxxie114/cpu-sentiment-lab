"""Model-free feasibility screen, not a training run or a frozen protocol.

Run with PR27 src on PYTHONPATH. A swap must have a neutral leaf witness in
an eligible tree, be a single WordPiece change, and pass both key screens.
The edited input never gets a label. Files written by this script are aggregate only.
"""
import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from cpu_sentiment.composition_data import exact_entries, TREE_HASHES
from cpu_sentiment.data import canonical, sha256, HASHES
from cpu_sentiment.kd_cache import ASSETS, digest
from cpu_sentiment.repr_data import inputs
from cpu_sentiment.repr_model import read_tokenizer
from cpu_sentiment.research_ordinal import read_fine_train
from cpu_sentiment.research_tree_audit import parse
from cpu_sentiment.scratch_data import key, SHARD, SHARD_SHA
from cpu_sentiment.util import rss_mb

SALT = 'neutral-leaf-swap-feasibility-v1'
# Inflection-preserving classes, not a guarantee of meaning or grammaticality.
CLASSES = ('movie film', 'movies films', 'script screenplay', 'scripts screenplays',
           'story tale', 'stories tales', 'director filmmaker', 'directors filmmakers',
           'theater cinema', 'theaters cinemas', 'kid child', 'kids children',
           'actor performer', 'actors performers', 'viewer spectator', 'viewers spectators',
           'scene sequence', 'scenes sequences', 'ending finale', 'beginning opening',
           'comedy drama thriller', 'comedies dramas thrillers', 'novel book', 'novels books',
           'picture flick', 'pictures flicks', 'role part', 'roles parts', 'dialogue dialog')
ALTS = {w: tuple(y for y in group.split() if y != w) for group in CLASSES for w in group.split()}
STOP = set("not n't n’t no never neither nor hardly scarcely barely without least most more less very too only but except if yet rather so really quite extremely utterly totally than ever nothing nobody none nowhere can't cannot don't doesn't didn't isn't wasn't won't aren't weren't couldn't shouldn't wouldn't hardly".split())


@dataclass(frozen=True)
class Edit:
    source_id: str
    root_id: str
    position: int
    clean: str
    edited: str


def check_files(root, config):
    data = root/'data'
    allowed = {'sst/stsa.' + form + '.' + split for form in ['fine', 'binary'] for split in ['train', 'dev']}
    exact_entries(data, allowed | {SHARD}, {'sst'})
    exact_entries(root/'teacher', set(ASSETS))
    exact_entries(root/'tree-data', {'tree-a.txt','tree-b.txt'})
    wanted = {data/n: HASHES[Path(n).name] for n in allowed}
    wanted[data/SHARD] = SHARD_SHA
    wanted[config] = 'c4fd68f81261b63fddae1508b1dc8bf489c6048ee181af3fa1798377b54ecfff'
    wanted[root/'teacher'/'vocab.txt'] = ASSETS['vocab.txt']
    for name,h in zip(('tree-a.txt','tree-b.txt'),TREE_HASHES):
        wanted[root/'tree-data'/name] = h
    for f,h in wanted.items():
        if f.is_symlink() or sha256(f) != h:
            raise ValueError('unexpected input: '+f.name)
    return {p.name:v for p,v in wanted.items()}


def neutral_positions(node):
    if not node.children:
        if len(node.words) != 1:
            raise ValueError('malformed leaf')
        return (node.label == 2,)
    return tuple(x for child in node.children for x in neutral_positions(child))


def replacements(tokens, neutral, donors):
    if len(tokens) != len(neutral):
        raise ValueError('misaligned leaves')
    if sum(w.isalpha() for w in tokens) < 6:
        return
    for i, word in enumerate(tokens):
        if not neutral[i] or word not in ALTS:
            continue
        window = tokens[max(0,i-2):i+3]
        if any(w in STOP or w.endswith(("n't", 'n’t')) for w in window):
            continue
        for other in ALTS[word]:
            if other not in donors or other in tokens:
                continue
            if i and tokens[i-1] in ('a','an') and (word[0] in 'aeiou') != (other[0] in 'aeiou'):
                continue
            yield i, ' '.join(tokens[:i]+[other]+tokens[i+1:])


def witnessed(root, allowed_ids, wanted, forbidden):
    tree_dir=root/'tree-data'
    lines=(tree_dir/'tree-a.txt').read_text().splitlines()
    if lines != (tree_dir/'tree-b.txt').read_text().splitlines() or len(lines) != 8544:
        raise ValueError('train tree mirror mismatch')
    ids=defaultdict(deque)
    fine=read_fine_train(root/'data'/'sst'/'stsa.fine.train')
    count=Counter((key(t),y) for _,t,y in fine)
    for rid,t,y in fine:
        ids[(canonical(t),y)].append(rid)
    witnesses=defaultdict(list);donors=set();eligible=0
    for line in lines:
        node=parse(line);text=' '.join(node.words);q=ids[(canonical(text),node.label)]
        if not q:
            raise ValueError('root multiset mismatch')
        rid=q.popleft()
        if rid not in allowed_ids or key(text) in forbidden or count[(key(text),node.label)] != 1:
            continue
        eligible+=1;stack=[node]
        while stack:
            v=stack.pop();stack.extend(v.children)
            if not v.children and v.label == 2:
                donors.add(v.words[0].casefold())
            if len(v.words)<6 or v.label==2:
                continue
            s=' '.join(v.words).casefold(); row=wanted.get(s)
            if row is not None and row.label == int(v.label>2) and any(w in ALTS for w in s.split()):
                witnesses[row.id].append((rid,neutral_positions(v)))
    if any(ids.values()):
        raise ValueError('missing training tree')
    return witnesses, donors, eligible


def sequences(tok, texts):
    return [tuple(x) for x in tok(texts,truncation=False,padding=False,return_attention_mask=False)['input_ids']]


def one_piece(a,b):
    return (len(a) == len(b) <= 64 and 100 not in a and 100 not in b and
            sum(x!=y for x,y in zip(a,b)) == 1)


def screen(root, config):
    bound=check_files(root,config);data=root/'data';tok=read_tokenizer(root/'teacher');tok.model_max_length=100000
    expanded,roots,held,_,_,_=inputs(data,json.loads(config.read_text()))
    blocked=[r.text for r in held]
    for form in ('fine','binary'):
        blocked.extend(line.split(maxsplit=1)[1] for line in (data/'sst'/('stsa.'+form+'.dev')).read_text().splitlines())
    held_keys={key(t) for t in blocked};held_seq={s[:63]+(102,) if len(s)>64 else s for s in sequences(tok,blocked)}
    texts=[r.text for r in expanded];seq=sequences(tok,texts)
    clean_seq={s[:63]+(102,) if len(s)>64 else s for s in seq}
    full_train=[t for _,t,_ in read_fine_train(data/'sst'/'stsa.fine.train')]
    seen_keys=held_keys|{key(t) for t in texts+full_train};seen_seq=clean_seq|held_seq|set(sequences(tok,full_train))
    safe={r.id:s for r,s in zip(expanded,seq) if key(r.text) not in held_keys and (s[:63]+(102,) if len(s)>64 else s) not in held_seq}
    if not {r.id for r in roots}<=set(safe):
        raise ValueError('root eligibility must be reviewed')
    wanted={r.text.casefold():r for r in expanded if r.id in safe and len(safe[r.id])<=64}
    witnesses,donors,nroots=witnessed(root,{r.id for r in roots},wanted,held_keys)
    candidates=[]
    for r in wanted.values():
        if r.id not in witnesses:
            continue
        rid,mask=min(witnesses[r.id],key=lambda pair:digest([SALT,'witness',r.id,*pair]))
        for pos,edited in replacements(r.text.casefold().split(),mask,donors):
            candidates.append(Edit(r.id,rid,pos,r.text,edited))
    if not candidates:
        raise ValueError('empty screen')
    edited_seq=sequences(tok,[v.edited for v in candidates]);picked=set();selection=[];counts=Counter()
    for e,s in sorted(zip(candidates,edited_seq),key=lambda pair:digest([SALT,'rank',pair[0].source_id,pair[0].edited])):
        if e.source_id in picked:counts['additional_option']+=1;continue
        if key(e.edited) in seen_keys or s in seen_seq:counts['key_or_wordpiece_match']+=1;continue
        if not one_piece(safe[e.source_id],s):counts['not_one_piece_or_unknown']+=1;continue
        picked.add(e.source_id);seen_keys.add(key(e.edited));seen_seq.add(s);selection.append(e)
    labels={r.id:r.label for r in expanded};by_source=Counter(e.root_id for e in selection)
    summary=dict(phase='model-free feasibility; no training or scoring',scope='Expanded SST train, historical internal and full dev exclusion; not review-disjoint.',
                 files=bound,screen_sha256=sha256(Path(__file__)),raw_expanded=len(expanded),eligible_expanded=len(safe),
                 eligible_roots=len(roots),eligible_train_tree_witnesses=nroots,rows_with_witness=len(witnesses),
                 options=len(candidates),rejected_options=dict(counts),selected=len(selection),
                 distinct_witness_roots=len(by_source),largest_witness_count=max(by_source.values(),default=0),
                 original_source_label_counts=dict(Counter(labels[e.source_id] for e in selection)),
                 selected_pairs_sha256=digest([[e.source_id,e.root_id,e.position,e.clean,e.edited] for e in selection]),
                 held_match_count=sum(key(e.edited) in held_keys for e in selection),edited_human_labels=0,
                 scored_models=0,original_test_opened=False,peak_mib=rss_mb())
    return selection,summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['root','config','out']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();_,summary=screen(a.root,a.config)
    with a.out.open('x') as f:json.dump(summary,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(summary,indent=2))

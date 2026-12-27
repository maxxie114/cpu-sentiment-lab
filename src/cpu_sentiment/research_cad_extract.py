"""Privacy-conscious train-only extraction of weak sentence pairs from human-edited document pairs."""
import csv
from collections import defaultdict,Counter
import difflib
import re

from .data import sha256
from .kd_cache import digest
from .research_imdb import key as review_hash, read_train
from .scratch_data import key


def sentences(x):
    x=re.sub(r'(?i)<\s*br\s*/?>','\n',x)
    return [re.sub(r'\s+',' ',z).strip() for z in re.split(r'(?<=[.!?])\s+|\n+',x) if z.strip()]


def paired_reviews(p):
    d=defaultdict(list)
    with p.open(encoding='utf-8',newline='') as f:
        v=csv.DictReader(f,delimiter='\t')
        if v.fieldnames!=['Sentiment','Text','batch_id']:raise ValueError('Wrong original pair schema')
        for o in v:
            if o['Sentiment'] not in ('Negative','Positive') or not o['Text'] or not o['batch_id']:
                raise ValueError('Invalid paired record')
            d[o['batch_id']].append((int(o['Sentiment']=='Positive'),o['Text']))
    out={}
    for k,ls in d.items():
        if len(ls)!=2 or {s for s,x in ls}!={0,1}:raise ValueError('Not exact balanced binary pairs')
        z=sorted(ls);out[k]=(z[1][1],z[0][1])
    if len(out)!=1707:raise ValueError('Wrong paired TRAIN count')
    return out


def proposals(cad_path, train_path, blocked, c):
    if cad_path.name!='train_paired.tsv' or sha256(cad_path)!=c['train_pairs_sha256']:raise ValueError('Wrong paired TRAIN archive')
    docs=paired_reviews(cad_path); tx,ty=read_train(train_path)
    allowed=defaultdict(set)
    for x,y in zip(tx,ty):allowed[review_hash(x)].add(int(y))
    out=[];counts=Counter();seen=set()
    for group,(p,n) in sorted(docs.items()):
        exact=((allowed.get(review_hash(p))=={1}) or (allowed.get(review_hash(n))=={0}))
        if not exact:counts['no_exact_known_train_origin']+=1;continue
        pp,nn=sentences(p),sentences(n)
        if min(len(pp),len(nn))<3:counts['under_three_sentences']+=1;continue
        if not(set(map(key,pp))&set(map(key,nn))):counts['no_shared_context']+=1;continue
        matches=difflib.SequenceMatcher(None,[key(z) for z in pp],[key(z) for z in nn],autojunk=False)
        accepted=0
        for op,i,j,k,l in matches.get_opcodes():
            if op!='replace' or j-i!=1 or l-k!=1:continue
            x,y=pp[i],nn[k];kx,ky=key(x),key(y)
            if not all(c['min_words']<=len(z.split())<=c['max_words'] for z in (kx,ky)):continue
            if kx in blocked or ky in blocked:counts['collision_sst_corpus']+=1;continue
            score=difflib.SequenceMatcher(None,kx.split(),ky.split(),autojunk=False).ratio()
            if not c['min_similarity']<=score<=c['max_similarity']:continue
            if (kx,ky) in seen:continue
            seen.add((kx,ky)); out.append((group,x,y,score)); accepted+=1
        if accepted:counts['eligible_groups']+=1
        else:counts['no_eligible_aligned_sentence']+=1
    return out,dict(train_doc_pairs=len(docs),known_imdb_train_rows=len(tx),counters=dict(counts),
                    provisional_sentence_pairs=len(out),provisional_sha256=digest(out),original_test_opened=False)

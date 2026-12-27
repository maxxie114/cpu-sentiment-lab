"""Read-only aggregate audit. No teacher scoring, student fitting or test access.

The primary data/roster builders are shared. The storage checks here reconstruct
indices and slice every ragged row separately from the production cache reader.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

import edit_screen as es
from frozen_cache import check
from frozen_cache import (GOLD, EDIT, ROOTS, RANK, STEP, N, digest, sha256, read,
                          read_tokenizer, rd, cpu, encoded, save_new)


def verify(root,folder,config,pin):
    check(sha256(folder/'manifest.json')==pin,'manifest')
    m=read(folder/'manifest.json');lock=read(folder/'lock.json');summary=read(folder/'summary.json')
    check(m['lock']==sha256(folder/'lock.json') and m['base']==sha256(folder/'base'/'record.json'),'base binding')
    check(lock['inputs']==es.check_files(root,config),'input binding')
    pairs,info=es.screen(root,config)
    check(info['selected_pairs_sha256']==lock['roster']['pairs'],'pair commitment')
    expanded,roots,held,_,_,_=rd.inputs(root/'data',read(config))
    check((len(expanded),len(roots),len(pairs))==(GOLD,ROOTS,EDIT),'counts')
    tok=read_tokenizer(root/'teacher')
    def ids(texts):
        result=[]
        for j in range(0,len(texts),1024):
            result.extend(tok(texts[j:j+1024],padding=False,truncation=True,max_length=64,
                              return_attention_mask=False)['input_ids'])
        return result
    tokens=ids([r.text for r in expanded]+[p.edited for p in pairs]);by_id={r.id:i for i,r in enumerate(expanded)}
    check(digest(tokens)==lock['roster']['token_ids'],'tokens digest')
    def array(d,name):
        p=d/(name+'.npy');check(sha256(p)==read(d/'record.json')['arrays'][name],'array mismatch')
        return np.load(p,mmap_mode='r',allow_pickle=False)
    base=folder/'base';t=array(base,'tokens');lengths=array(base,'lengths');gold=array(base,'gold')
    clean_idx=array(base,'source_ix');ridx=array(base,'root_ix')
    check(ridx.tolist()==[by_id[r.id] for r in roots] and clean_idx.tolist()==[by_id[p.source_id] for p in pairs],'row ordering')
    check(gold.tolist()==[r.label for r in expanded] and len(gold)==GOLD,'gold-only boundary')
    check(lengths.tolist()==list(map(len,tokens)) and all(t[i,:len(s)].tolist()==s and not t[i,len(s):].any()
          for i,s in enumerate(tokens)),'individual padded row mismatch')
    held_text=[r.text for r in held]
    for form in ['fine','binary']:
        p=root/'data'/'sst'/f'stsa.{form}.dev';held_text.extend(x.split(maxsplit=1)[1] for x in p.read_text().splitlines())
    forbidden=set(map(tuple,ids(held_text)));check(not forbidden.intersection(map(tuple,tokens)),'held input match')
    groups=defaultdict(list)
    for i,s in enumerate(tokens):groups[tuple(s)].append(i)
    collisions=[ix for ix in groups.values() if len(ix)>1]
    check(all(max(ix)<GOLD for ix in collisions),'duplicate synthetic input')
    conflict=sum(len({int(gold[i]) for i in ix})>1 for ix in collisions)
    roots_set=set(ridx.tolist());views=set(clean_idx.tolist())
    row=nt=0;logits=[];feature_l2=[];size=0
    for j,h in enumerate(m['parts']):
        d=folder/f'part-{j:03d}';check(sha256(d/'record.json')==h,'chunk digest')
        rec=read(d/'record.json');s=tokens[row:row+STEP];end=row+len(s)
        check(rec['identity']==dict(begin=row,end=end,cache=m['lock'],sequences=digest(s)),'order or slice')
        y=array(d,'logits');z=array(d,'features');size+=y.nbytes+z.nbytes
        check(y.shape==(len(s),2) and y.dtype==np.float32 and np.isfinite(y).all(),'logits')
        check(z.dtype==np.float16 and np.isfinite(z).all(),'hidden states')
        offset=0
        for seq in s:
            part=z[offset:offset+len(seq)];offset+=len(seq)
            check(part.shape==(len(seq),2,RANK),'ragged indexing')
            feature_l2.append(np.linalg.norm(part[0].astype(np.float32),axis=1))
        check(offset==len(z),'unconsumed token features');nt+=offset;logits.append(y);row=end
    check(row==N and nt==sum(map(len,tokens)),'coverage')
    feature_l2=np.array(feature_l2);check(feature_l2.min()>0,'empty CLS feature')
    y=np.concatenate(logits).astype(np.float64);margin=y[:,1]-y[:,0]
    before=margin[clean_idx];after=margin[GOLD:];delta=after-before
    changed=(before>0)!=(after>0);counts=summary['shift']
    check(int(changed.sum())==counts['changed'] and int(((before>0)&(after<=0)).sum())==counts['pos_to_neg']
          and int(((before<=0)&(after>0)).sum())==counts['neg_to_pos'],'polarity transitions')
    check(abs(float(delta.mean())-counts['mean_signed_margin_change'])<1e-12 and
          abs(float(abs(delta).mean())-counts['mean_absolute_margin_change'])<1e-12,'margin shifts')
    by_witness=Counter(p.root_id for p in pairs);flips=Counter(p.root_id for i,p in enumerate(pairs) if changed[i])
    return dict(manifest_sha256=pin,all_rows_retokenized=row,ragged_tokens=nt,feature_and_logit_bytes=size,
                unique_clean_token_sequences=GOLD-sum(len(ix)-1 for ix in collisions),collision_groups=len(collisions),
                conflicting_collision_groups=conflict,root_rows_in_collisions=sum(len(roots_set.intersection(ix)) for ix in collisions),
                edit_sources_in_collisions=sum(len(views.intersection(ix)) for ix in collisions),held_token_matches=0,
                edits_with_human_labels=0,distinct_witnesses=len(by_witness),witnesses_with_flips=len(flips),
                teacher_flip_fraction=float(changed.mean()),median_absolute_change=float(np.median(abs(delta))),
                p95_absolute_change=float(np.quantile(abs(delta),.95)),
                equal_float32_logits=int((y[clean_idx]==y[GOLD:]).all(1).sum()),
                changed_teacher_class=int(changed.sum()),teacher_inference_repeated_here=False,
                caveat='Checks row identities, integrity and arithmetic, not independent re-inference or human correctness.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','folder','config','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);a=p.parse_args();cpu(2)
    info=verify(a.root,a.folder,a.config,a.pin);save_new(a.out,encoded(info));print(json.dumps(info,indent=2))

"""Model-free all-train-tree coverage matched to an explicitly reduced old cohort."""
from collections import Counter,defaultdict,deque
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from . import composition_data as tree
from . import phrase_target_data as old
from .data import Row,canonical
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .research_ordinal import read_fine_train
from .research_tree_audit import parse
from .scratch_data import key
from .util import get_json

SALT='train-phrase-coverage-match-v1-20261227'
OLD_SELECTION='79c423bfda8fad651e27d6bd1f5136106909dc34934e8f9071b19b3318a972e7'


def old_root(row):
    fields=row.id.split(':')
    if len(fields)<6 or fields[0]!='phrase' or fields[-1] not in ('0','1','2','3','4'):
        raise ValueError('Invalid archived phrase provenance')
    root=':'.join(fields[2:-2])
    if not root.startswith('train:'):raise ValueError('Wrong archived root')
    return root


def match_slots(old_rows,seq,groups):
    """Max flow bucket -> normalized phrase -> distinct witnessing root.

    groups maps norm to (label, exact text, [(root,grade,path), ...]); all
    associated occurrences must have the exact text and same binary polarity.
    Stable digest ranks fully determine node/edge ordering, not model outputs.
    """
    if len(old_rows)!=len(seq):raise ValueError('Slot and sequence counts differ')
    demand=Counter((r.label,len(s)) for r,s in zip(old_rows,seq))
    buckets=sorted(demand)
    ordered=sorted(groups,key=lambda x:digest([SALT,'group-order',x]))
    roots=sorted({v[0] for n in ordered for v in groups[n][2]},key=lambda x:digest([SALT,'root-order',x]))
    nb,ng,nr=len(buckets),len(ordered),len(roots);source=0;b0=1;g0=b0+nb;r0=g0+ng;sink=r0+nr
    bi={b:b0+i for i,b in enumerate(buckets)};ri={r:r0+i for i,r in enumerate(roots)}
    rr=[];cc=[];vv=[]
    def edge(a,b,c):rr.append(a);cc.append(b);vv.append(c)
    for bucket in buckets:edge(source,bi[bucket],demand[bucket])
    for i,n in enumerate(ordered):
        label,text,occ,length=groups[n];bucket=(label,length)
        if bucket not in bi:raise ValueError('Unexpected candidate bucket')
        edge(bi[bucket],g0+i,1)
        for root in sorted({o[0] for o in occ},key=lambda x:digest([SALT,'edge',n,x])):edge(g0+i,ri[root],1)
    for root in roots:edge(ri[root],sink,1)
    graph=coo_matrix((np.asarray(vv,dtype=np.int64),(rr,cc)),shape=(sink+1,sink+1)).tocsr()
    flow=maximum_flow(graph,source,sink).flow.tocsr();bybucket=defaultdict(list);used=set()
    for i,n in enumerate(ordered):
        row=flow.getrow(g0+i);positive=[int(c) for c,v in zip(row.indices,row.data) if r0<=c<sink and v>0]
        if not positive:continue
        if len(positive)!=1:raise ValueError('Invalid group flow')
        root=roots[positive[0]-r0]
        if root in used:raise ValueError('Repeated source root')
        used.add(root);label,text,occ,length=groups[n]
        witnesses=[o for o in occ if o[0]==root]
        witness=min(witnesses,key=lambda x:digest([SALT,'witness',n,list(x)]))
        _,grade,path=witness
        bybucket[(label,length)].append(Row('coverage:'+digest([n,label])+':'+root+':'+str(grade)+':'+path,text,label))
    deficits={f'{b[0]}:{b[1]}':demand[b]-len(bybucket[b]) for b in buckets if demand[b]!=len(bybucket[b])}
    if deficits:return [],dict(feasible=False,matched=sum(map(len,bybucket.values())),needed=len(old_rows),deficits=deficits,
                               eligible_groups=ng,eligible_roots=nr)
    for b,items in bybucket.items():items.sort(key=lambda r:digest([SALT,'slot-order',r.id]))
    index=Counter();result=[]
    for oldrow,tokens in zip(old_rows,seq):
        b=(oldrow.label,len(tokens));result.append(bybucket[b][index[b]]);index[b]+=1
    if len({key(r.text) for r in result})!=len(result) or len(used)!=len(result):raise ValueError('Selected phrases or roots not unique')
    return result,dict(feasible=True,matched=len(result),needed=len(old_rows),eligible_groups=ng,eligible_roots=nr,
                       bucket_demand={f'{b[0]}:{b[1]}':demand[b] for b in buckets},selected_sha256=digest([[r.id,r.text,r.label] for r in result]))


def prepare(data,base,tree_a,tree_b,prior):
    tree.validate_inputs(data,base,tree_a,tree_b,prior)
    oldrows,oldaudit=old.prepare(data,base,tree_a,tree_b,prior)
    if not oldaudit['feasible'] or oldaudit['selected_sha256']!=OLD_SELECTION or len(oldrows)!=1206:raise ValueError('Archived sample changed')
    model,tok,_=load_bundle(Path(base));del model
    tok.model_max_length=1000000
    all_oldrows=oldrows;all_oldseq=teacher_tokens(tok,all_oldrows,64);oldroots={old_root(r) for r in all_oldrows}
    if all_oldrows[137].label!=1 or len(all_oldseq[137])!=61:raise ValueError('Original unsupported slot changed')
    oldrows=all_oldrows[:137]+all_oldrows[138:];oldseq=all_oldseq[:137]+all_oldseq[138:]
    _,roots,internal,dev,_,_=inputs(Path(data),get_json(Path(prior)));allowed={r.id for r in roots}
    if not oldroots<=allowed:raise ValueError('Archived roots outside allowed training roots')
    held={key(r.text) for r in internal+dev}
    for p in (Path(data)/'sst/stsa.fine.dev',Path(data)/'sst/stsa.binary.dev'):
        held.update(key(x.split(maxsplit=1)[1]) for x in p.read_text().splitlines())
    exclude=held|{key(r.text) for r in roots+all_oldrows}
    ar=Path(tree_a).read_text().splitlines();br=Path(tree_b).read_text().splitlines()
    if ar!=br or len(ar)!=8544:raise ValueError('Tree mirrors differ')
    fine=read_fine_train(Path(data)/'sst/stsa.fine.train');official=defaultdict(deque)
    normalized_counts=Counter((key(text),grade) for _,text,grade in fine)
    for rid,text,grade in fine:official[(canonical(text),grade)].append(rid)
    occurrences=defaultdict(list);c=Counter()
    for src in ar:
        rootnode=parse(src);rt=' '.join(rootnode.words);q=official[(canonical(rt),rootnode.label)]
        if not q:c['mismatched_roots']+=1;continue
        rid=q.popleft();c['matched_roots']+=1
        if normalized_counts[(key(rt),rootnode.label)]!=1:c['ambiguous_roots']+=1;continue
        if rid not in allowed or key(rt) in held:
            c['held_roots']+=1;continue
        def visit(node,path):
            text=' '.join(node.words);k=key(text)
            if k not in exclude:occurrences[k].append((rid,text,node.label,path))
            else:c['excluded_occurrences']+=1
            for j,child in enumerate(node.children):visit(child,path+'.'+str(j))
        visit(rootnode,'n')
    if c['matched_roots']!=8544 or c['mismatched_roots'] or any(official.values()):raise ValueError('Train root text/grade multiset mismatch')
    demand=Counter((r.label,len(s)) for r,s in zip(oldrows,oldseq));groups={};stats=Counter()
    for norm,occ in occurrences.items():
        kinds={0 if x[2]<2 else 1 if x[2]>2 else 2 for x in occ}
        if len(kinds)!=1 or 2 in kinds:stats['neutral_or_conflicting_groups']+=1;continue
        label=next(iter(kinds))
        eligible=[x for x in occ if x[0] not in oldroots]
        if not eligible:stats['old_source_roots_only']+=1;continue
        rep=min(eligible,key=lambda x:digest([SALT,'representative',norm,list(x)]));text=rep[1]
        length=len(tok(text,add_special_tokens=True,truncation=False)['input_ids'])
        if length>64 or (label,length) not in demand:stats['unmatched_length_or_label']+=1;continue
        witnesses=[(r,g,p) for r,t,g,p in eligible if t==text]
        groups[norm]=(label,text,witnesses,length)
    result,summary=match_slots(oldrows,oldseq,groups)
    if result:
        newseq=teacher_tokens(tok,result,64)
        if any((a.label,len(x))!=(b.label,len(y)) for a,x,b,y in zip(oldrows,oldseq,result,newseq)):
            raise ValueError('Label/length slot mismatch')
    return result,dict(**summary,old_selection_sha256=OLD_SELECTION,old_source_roots=len(oldroots),allowed_roots=len(allowed),
                       removed_original_slot=137,removed_label=1,removed_length=61,
                       old_reduced_sha256=digest([[r.id,r.text,r.label] for r in oldrows]),
                       root_counters=dict(c),pool_counters=dict(stats),pool_unique_groups=len(occurrences),
                       original_test_opened=False,model_predictions_used=False,
                       note='Separate reduced comparison after both pre-training feasibility failures; all 1206 old phrase keys/roots excluded.')

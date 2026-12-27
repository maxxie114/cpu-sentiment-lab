"""Model-free all-train-tree phrase coverage with disclosed two-slot length exchange."""
from collections import Counter,defaultdict,deque
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from . import composition_data as tree
from . import phrase_target_data as old
from . import phrase_target_train as prior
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


def prepare(data,base,tree_a,tree_b,prior_config):
    tree.validate_inputs(data,base,tree_a,tree_b,prior_config)
    oldrows,oldaudit=old.prepare(data,base,tree_a,tree_b,prior_config)
    if not oldaudit['feasible'] or oldaudit['selected_sha256']!=OLD_SELECTION or len(oldrows)!=1206:raise ValueError('Archived sample changed')
    model,tok,_=load_bundle(Path(base));del model
    tok.model_max_length=1000000
    oldseq=teacher_tokens(tok,oldrows,64);oldroots={old_root(r) for r in oldrows}
    _,roots,internal,dev,_,_=inputs(Path(data),get_json(Path(prior_config)));allowed={r.id for r in roots}
    rootseq=teacher_tokens(tok,roots,64)
    cfg=get_json(Path(__file__).parents[2]/'configs/research-phrase-target-v1.json')
    plans={s:prior.plan(s,len(oldrows),len(roots),cfg) for s in cfg['seeds']}
    def padding(seq,steps):
        return [max([len(seq[k]) for k in st['phrases']]+[len(rootseq[k]) for k in st['roots']]) for st in steps]
    expected={s:padding(oldseq,steps) for s,steps in plans.items()}
    special=[i for i,(r,x) in enumerate(zip(oldrows,oldseq)) if r.label==1 and len(x)==61]
    if special!=[137]:raise ValueError('Original one-slot deficit identity changed')
    special=special[0];batch=next(st for st in plans[461] if special in st['phrases'])
    partner=[j for j in batch['phrases'] if oldrows[j].label==0 and len(oldseq[j])<len(oldseq[special])]
    partner.sort(key=lambda j:digest([SALT,'exchange-partner',special,j]))
    valid=[]
    for j in partner:
        trial=list(oldseq);trial[special],trial[j]=trial[j],trial[special]
        if all(padding(trial,plans[s])==expected[s] for s in cfg['seeds']):valid.append(j)
    if not valid:return [],dict(feasible=False,reason='No partner preserves both seeds batch padding',original_test_opened=False)
    if not oldroots<=allowed:raise ValueError('Archived roots outside allowed training roots')
    held={key(r.text) for r in internal+dev}
    for p in (Path(data)/'sst/stsa.fine.dev',Path(data)/'sst/stsa.binary.dev'):
        held.update(key(x.split(maxsplit=1)[1]) for x in p.read_text().splitlines())
    exclude=held|{key(r.text) for r in roots+oldrows}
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
    demand=Counter((r.label,len(s)) for r,s in zip(oldrows,oldseq));needed=set(demand)
    for j in valid:
        needed.add((oldrows[special].label,len(oldseq[j])))
        needed.add((oldrows[j].label,len(oldseq[special])))
    groups={};stats=Counter()
    for norm,occ in occurrences.items():
        kinds={0 if x[2]<2 else 1 if x[2]>2 else 2 for x in occ}
        if len(kinds)!=1 or 2 in kinds:stats['neutral_or_conflicting_groups']+=1;continue
        label=next(iter(kinds))
        eligible=[x for x in occ if x[0] not in oldroots]
        if not eligible:stats['old_source_roots_only']+=1;continue
        rep=min(eligible,key=lambda x:digest([SALT,'representative',norm,list(x)]));text=rep[1]
        length=len(tok(text,add_special_tokens=True,truncation=False)['input_ids'])
        if length>64 or (label,length) not in needed:stats['unmatched_length_or_label']+=1;continue
        witnesses=[(r,g,p) for r,t,g,p in eligible if t==text]
        groups[norm]=(label,text,witnesses,length)
    trials=[];result=[];summary={};chosen=None
    for j in valid:
        trial=list(oldseq);trial[special],trial[j]=trial[j],trial[special]
        td=Counter((r.label,len(x)) for r,x in zip(oldrows,trial))
        filtered={n:g for n,g in groups.items() if (g[0],g[3]) in td}
        result,summary=match_slots(oldrows,trial,filtered)
        trials.append(dict(partner_slot=j,partner_length=len(oldseq[j]),feasible=summary['feasible'],matched=summary['matched'],deficits=summary.get('deficits',{})))
        if result:chosen=j;break
    if result:
        newseq=teacher_tokens(tok,result,64)
        if any(a.label!=b.label for a,b in zip(oldrows,result)):raise ValueError('Label slot mismatch')
        different=[i for i,(x,y) in enumerate(zip(oldseq,newseq)) if len(x)!=len(y)]
        if different!=sorted([special,chosen]):raise ValueError('Length changes exceed specified swap')
        if len(newseq[special])!=len(oldseq[chosen]) or len(newseq[chosen])!=len(oldseq[special]):raise ValueError('Incorrect length exchange')
        if any(padding(newseq,plans[s])!=expected[s] for s in cfg['seeds']):raise ValueError('Batch padding changed')
    if not summary:summary=dict(feasible=False,matched=0,needed=len(oldrows),deficits={})
    return result,dict(**summary,old_selection_sha256=OLD_SELECTION,old_source_roots=len(oldroots),allowed_roots=len(allowed),
                       root_counters=dict(c),pool_counters=dict(stats),pool_unique_groups=len(occurrences),
                       amendment=dict(special_slot=special,partner_slot=chosen,partner_candidates=valid,trials=trials,
                                      old_padding_sha256={str(s):digest(expected[s]) for s in cfg['seeds']}),
                       original_test_opened=False,model_predictions_used=False,
                       note='Post-feasibility amendment; two swapped token lengths; exact padded batch maxima in both seeds.')

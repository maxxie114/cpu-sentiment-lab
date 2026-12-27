"""Resolve pinned helpers, check live initialization, build closed-block teacher contexts."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import math,sys,importlib,os,platform
import numpy as np
import contracts as c
import guard as g
from guard import check,sha,pin,tag,digest,read,save,filehash,load,FOLDS,SEEDS,MODES


def add_inputs(p):
    for k in (*c.PINS,'preflight','reader','sparse','sources','execution'):p.add_argument('--'+k,required=True,type=Path)
    return p

def sources(a):
    refs=c.parents(**{n:getattr(a,n) for n in c.PINS});student,pilot,rep,lex,graph,timing=refs
    pre=load(a.preflight/'preflight.json',g.PREFLIGHT);pin(a.preflight/'contracts.py',g.PLANLIB);pin(a.preflight/'verify_preflight.py',g.VERIFIER)
    for n,h in pre['sources'].items():pin(a.preflight/n,h)
    for n,h in c.HELPERS.items():pin((a.reader if n in ['anchors.py','cohorts.py'] else a.structure)/n,h)
    for n,h in g.AMBIENT.items():pin(a.execution/n,h)
    for n,h in student['execution_helpers'].items():pin(a.execution/(n+'.py'),h)
    for n,h in [('span_probe.py',student['prior_source']),('DESIGN.md','125467400aea24815795fd4710da4ef026afce09897647f98591b24a6a8f58ce'),('prior-readout.json','2c9992278ecf50838f034327806b11e006e2584587e811677f92b6c265f3d584')]:pin(a.sparse/n,h)
    tree={p.name:sha(p) for p in a.sources.glob('*.py')};check(len(tree)==73 and digest(tree)==g.TREE and a.sources.name=='cpu_sentiment','PR27 source tree')
    check(pre['configuration']==c.blueprint() and pre['timing']==c.timing(timing) and pre['timing']['passes'] and pre['parents']==c.PINS and pre['plan']==c.PLAN,'prior plan')
    return refs,pre

def bind_runtime(a):
    refs,pre=sources(a);s=refs[0];dirs=[a.sources.parent,a.execution,a.student/'span-net',a.pilot/'nested-student',a.lexical/'nb-complement',a.sparse,a.structure,a.preflight]
    sys.path[:0]=[str(x.resolve()) for x in dirs];import frozen_cache as fc
    fc.cpu(2);import torch,engine,net_core as core,net_study as st,net_eval as ne,linear,components as cc,transfer as tr,span_probe,build_rosters as b
    import cpu_sentiment.repr_model as rm
    for module,folder in [(fc,a.execution),(engine,a.execution),(core,dirs[2]),(st,dirs[2]),(ne,dirs[2]),(cc,dirs[3]),(tr,dirs[3]),(linear,dirs[4]),(span_probe,a.sparse),(b,a.preflight),(rm,a.sources)]:
        check(Path(module.__file__).resolve().parent==folder.resolve(),'runtime origin: '+module.__name__)
    check(fc.runtime()==s['runtime'] and digest(fc.runtime())==pre['runtime']['runtime_commitment'],'runtime fingerprint')
    check(core.ARCH==c.ARCH and core.SEEDS==SEEDS and core.BATCH==192 and core.EPOCHS==4 and core.RATE==.002 and core.DECAY==.02 and core.SMOOTH==.035 and tr.MIX==.35 and linear.ALPHA==.25,'recipe')
    check(st.MAX_BYTES==c.STATE and st.WINDOW==c.WINDOW and st.CAP==c.CAP and st.RESERVE==c.FLOOR,'budgets')
    check(all(c.rate(i,c.STEPS)==core.rate(i,c.STEPS) for i in range(c.STEPS)),'step rates')
    for seed in SEEDS:
        model,opt=core.construct(seed);check(core.weights(model.state_dict())==s['initial'][str(seed)] and sum(x.numel() for x in model.parameters())==1062786 and not opt.state,'pristine identity');del model,opt
    return SimpleNamespace(core=core,st=st,ne=ne,cc=cc,tr=tr,lin=linear,torch=torch,fc=fc,reader=span_probe,b=b,pre=pre,refs=refs,arch=c.ARCH,initial=s['initial'])

def block_context(rt,rows,labels,root_count,fit,query,assigned,inner,k,expected=None):
    check(k in FOLDS and len(fit)==len(set(fit)) and sorted(fit)==fit and len(query)==len(set(query)) and sorted(query)==query and set(fit).isdisjoint(query),'ordered disjoint sets')
    check(all(0<=j<root_count for j in query) and all(0<=j<len(rows) for j in fit) and len(rows)==len(labels),'roster bounds')
    tokens=[rows[i] for i in fit];roles=[i<root_count for i in fit];y=[int(labels[i]) for i in fit];lens=[len(w)+2 for w in tokens]
    check(set(y)=={0,1} and min(lens)>=3 and max(lens)<=64 and tag(assigned)==inner['assignment'],'fit data')
    order,rotation=rt.cc.rotate(tokens,roles,y,assigned);schedules={}
    for seed in SEEDS:
        plans=[rt.core.batches(lens,k,seed,e) for e in range(4)]
        hashes=[digest(z) for z in plans];batches=math.ceil(len(fit)/192);check(all(len(z)==batches for z in plans),'per-epoch schedule')
        if expected is not None:
            check(hashes==[x['passes'] for x in expected['streams'][str(seed)]] and tag(lens)==expected['lengths_hash'] and tag(fit)==expected['slot_hash'] and tag(query)==expected['outer']['query_hash'],'preflight order')
        schedules[str(seed)]=dict(steps=4*batches,per_epoch=batches,epoch_digests=hashes,checkpoints=[4*batches])
    x=[[101,*seq,102] for seq in tokens]
    meta=dict(block=k,n=len(fit),fit=tag(fit),query=tag(query),n_query=len(query),inner=inner,rotation=rotation,reference_digest=tag(y),lengths=tag(lens),roles=tag(roles),content_digest=digest(tokens),schedules=schedules)
    return dict(meta=meta,ids=fit,query=query,x=x,y=y,lens=lens,roles=roles,inner=np.asarray(assigned,dtype='i8'),order=order)

def prepare(a,rt,held=False):
    # Real-data adapter. Only called inside the gated executor. Recreate structure before reference access.
    pin(a.cache/'lock.json',c.LOCK);import census
    co,cc=census.dependencies(a.reader,a.pilot/'nested-student/components.py');roots,words,_,_=co.contents(a.cache);rows=roots+words
    check(len(roots)==c.ROOTS and len(rows)==len(set(rows))==c.TOTAL,'input census')
    spans,bags=cc.relations(rows);links=spans|bags;parts=sorted(cc.groups(len(rows),links));gt=census.g
    lanes=gt.assign(parts,c.ROOTS,c.TOTAL);check(lanes==census.independent_order(parts,c.ROOTS,c.TOTAL),'assignment')
    split=gt.split_summary(lanes,parts,c.ROOTS,spans,bags);check(split==rt.refs[4]['proposed'] and split['assignment']==c.ASSIGNMENT,'PR72')
    represented=[group for group in parts if group[0]<c.ROOTS];lookup={i:j for j,group in enumerate(represented) for i in group if i<c.ROOTS};groups=[lookup[i] for i in range(c.ROOTS)]
    check(tag(groups)==rt.pre['group_order'] and len(represented)==5213 and max(Counter(groups).values())==436,'group identity')
    layouts={}
    for k in FOLDS:
        v=rt.b.cut(rows,parts,links,lanes,k,split,cc);check(v==rt.pre['blocks'][str(k)],'preflight reconstruction')
        fit=[i for i,b in enumerate(lanes) if b!=k];query=[i for i,b in enumerate(lanes[:c.ROOTS]) if b==k];assigned,_=rt.b.independent(parts,fit)
        check(tag(assigned)==v['inner']['assignment'] and len(fit)==c.FIT and len(query)==c.QUERIES[k],'preflight slots')
        layouts[k]=(fit,query,assigned,v)
    del links,spans,bags,parts
    # The PR53 reader binds the original clean training roster only, never edits, dev or test data.
    r,ry,_,w,wy=rt.reader.load(a.cache);check(r==roots and w==words,'independent content order');labels=ry.tolist()+wy
    ctx={};queries={}
    for k,(fit,q,assigned,v) in layouts.items():
        inner={**v['inner'],'folds':[{n:x[n] for n in ('fold','fit','query','fit_hash','query_hash')} for x in v['inner']['folds']]}
        ctx[k]=block_context(rt,rows,labels,c.ROOTS,fit,q,np.asarray(assigned,dtype='i8'),inner,k,v)
        if held:queries[k]=(q,[[101,*rows[i],102] for i in q],[int(labels[i]) for i in q])
    verify_context(ctx,groups,c.ROOTS);return ctx,groups,queries

def verify_context(ctx,groups,nroots):
    check(set(ctx)==set(FOLDS) and len(groups)==nroots and set(groups)==set(range(max(groups)+1)),'five groups')
    seen=set();owner={}
    for k in FOLDS:
        t=ctx[k];m=t['meta'];q=t['query'];check(not seen.intersection(q) and m['block']==k and m['query']==tag(q) and tag(t['ids'])==m['fit'] and set(q).isdisjoint(t['ids']),'cross-fold identity');seen.update(q)
        for i in q:check(owner.setdefault(groups[i],k)==k,'query group split')
    check(seen==set(range(nroots)),'one query per root')
    for k,t in ctx.items():
        check(all(owner[groups[i]]!=k for i in t['ids'] if i<nroots),'fit group crossing')

def roster(ctx,groups):return dict(groups=tag(groups),blocks={str(k):t['meta'] for k,t in ctx.items()})

def check_teacher_inputs(t):
    m=t['meta'];check(m['fit']==tag(t['ids']) and m['reference_digest']==tag(t['y']) and m['content_digest']==digest([v[1:-1] for v in t['x']]) and tag(t['roles'])==m['roles'] and tag(t['lens'])==m['lengths'],'fit changed')
    check(tag(t['inner'])==m['inner']['assignment'] and tag(t['order'])==m['rotation']['rotation'] and sorted(t['order'].tolist())==list(range(m['n'])),'teacher slots')
    check([len(z) for z in t['x']]==t['lens'] and all(z[0]==101 and z[-1]==102 for z in t['x']),'special tokens')
    for i,j in enumerate(t['order']):
        check(all(t[f][i]==t[f][j] for f in ('inner','roles','y','lens')),'rotation stratum')

def feature_proof(t,rec,lin):
    # Independent presence counts; only the teacher fit, not any receiving label, contributes.
    j=rec['fold'];ix=np.flatnonzero(t['inner']!=j);q=np.flatnonzero(t['inner']==j);counts=[Counter(),Counter()]
    check(tag(ix)==rec['fit_hash'] and tag(q)==rec['query_hash'] and (len(ix),len(q))==(rec['fit'],rec['query']),'teacher exclusion')
    for i in ix:
        w=t['x'][i][1:-1];counts[t['y'][i]].update(set(w)|{(x+1)*30522+y for x,y in zip(w,w[1:])})
    keys=sorted(set(counts[0])|set(counts[1]));a,b=[np.array([1+count[k] for k in keys],dtype='f8') for count in counts]
    scales=np.log(b/b.sum())-np.log(a/a.sum());check(len(keys)==rec['width'] and tag(keys)==rec['vocab'] and lin.bytes_hash(scales,'<f8')==rec['scale'],'teacher features')
    proof=rec['numerics'];grad=proof['newton']['gradient'];check(abs(proof['newton']['objective']-proof['lbfgs']['objective'])<1e-6 and 0<=grad<1e-7 and proof['margin_bound']==math.sqrt(2)*grad/.25 and proof['max_margin_gap']<1e-4 and proof['min_abs_margin']>proof['margin_bound'],'solver proof')

def teacher_panel(rt,root,ctx,run,create,expected=None,stage=lambda:None):
    parent=root/'teachers';out={};all_hashes=[];count=0
    if create:g.create(parent)
    else:g.exact(parent,[str(k) for k in FOLDS]);previous=read(root/'targets.json',expected)
    for k in FOLDS:
        stage();t=ctx[k];m=t['meta'];check_teacher_inputs(t);key=digest(dict(run=run,block=k,order=m['fit'],inner=m['inner']['assignment']))
        spec=dict(structure=dict(components=m['inner'],rotation=m['rotation']),sample=dict(methods={'matched_block':dict(ordered_hash=m['fit'])},labels_digest=m['reference_digest']))
        target,z=rt.tr.inner_scores(parent/str(k),t,spec,key,create)
        check(z['protocol']==key and len(z['parts'])==5 and len({r['fold'] for r in z['parts']})==5 and z['probability_error']<1.e-13,'teacher panel')
        for r in z['parts']:
            check(r['protocol']==key and r['fold'] in FOLDS,'teacher key');all_hashes.extend([r['primary'],r['alternate']]);count+=r['query']
            if create:feature_proof(t,r,rt.lin)
        s=z['summary'];check(s['n']==m['n'] and s['pass_variation'] is True and c.variation(s['n'],s['changed'],s['mean_abs_change']),'variation gate')
        t['targets']=target;t['seal']=s;out[str(k)]=z
        stage()
        if create:print('Sealed inner teachers for block',k,flush=True)
    g.exact(parent,[str(k) for k in FOLDS])
    check(len(set(all_hashes))==50 and count==sum(t['meta']['n'] for t in ctx.values()),'teacher records');z=dict(run=run,blocks=out,receiving_slots=count,teachers=25)
    if create:
        for k in FOLDS:
            for j in FOLDS:g.sync(parent/str(k)/str(j))
            g.sync(parent/str(k))
        g.sync(parent);key=save(root/'targets.json',z);stage();return key
    check(z==previous,'target records changed');return expected

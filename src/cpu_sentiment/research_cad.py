"""Train-only human document edits under teacher-gated weak sentence supervision."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import Row, HASHES, sha256
from .kd_cache import TEACHER, REVISION, ASSETS, digest, load_teacher, predict as teacher_predict, teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_train import save
from .research_cad_extract import proposals
from .research_local_order import CON, NEG, encode, interval, predict, select, stats
from .research_ordinal import checkpoint
from .scratch_data import key
from .scratch_plus import hashes, tensor_batch
from .util import cpu, get_json, put_json, seed_all, rss_mb


def chosen(rows, margins, c):
    if not np.isfinite(margins).all() or margins.shape!=(2*len(rows),):raise ValueError('Misaligned teacher logits')
    mp,mn=np.split(margins,2); groups=defaultdict(list)
    for i,(g,p,n,sim) in enumerate(rows):
        if mp[i]>=c['minimum_teacher_margin'] and mn[i]<=-c['minimum_teacher_margin']:
            groups[g].append(i)
    ix=[min(v,key=lambda j:(-rows[j][3],digest(rows[j]))) for _,v in sorted(groups.items())]
    return ix,dict(teacher_gated_pairs_before_group_cap=sum(map(len,groups.values())),selected_pairs=len(ix),
                   mean_positive_teacher_margin=float(np.mean(mp[ix])) if ix else None,mean_negative_teacher_margin=float(np.mean(mn[ix])) if ix else None)


def shifted(n,seed):
    if n<2:raise ValueError('Need at least two paired rows')
    return np.roll(np.arange(n),1+seed%(n-1)).copy()


def fit_corpus(a,c,pri,roots,internal,dev,expanded):
    fp=a.data/'sst'/'stsa.fine.dev'
    if sha256(fp)!=HASHES[fp.name]:raise ValueError('Incorrect dev for overlap exclusion')
    all_dev={key(x.split(maxsplit=1)[1]) for x in fp.read_text().splitlines()}
    blocked=all_dev|{key(r.text) for r in expanded+roots+internal+dev}
    rows,audit=proposals(a.cad,a.imdb_train,blocked,c)
    if not rows:raise ValueError('Empty candidate train pool')
    teacher_file=a.out/'teacher-margin.npy';teacher_manifest=a.out/'teacher-margin.json'
    proof=dict(teacher=TEACHER,revision=REVISION,assets=ASSETS,alignment=audit['provisional_sha256'],token_limit=pri['max_length'])
    if teacher_file.exists():
        if get_json(teacher_manifest)!=dict(proof,sha256=sha256(teacher_file)):raise ValueError('Teacher cache mismatch')
        margins=np.load(teacher_file,allow_pickle=False)
    else:
        teacher,tok=load_teacher(a.teacher); t=time.monotonic()
        data=[Row(str(i),p,0) for i,(_,p,n,s) in enumerate(rows)]+[Row(str(i),n,0) for i,(_,p,n,s) in enumerate(rows)]
        z=teacher_predict(teacher,tok,teacher_tokens(tok,data,pri['max_length']),32).numpy()
        margins=z[:,1]-z[:,0];del teacher,tok
        tmp=teacher_file.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,margins,allow_pickle=False)
        tmp.replace(teacher_file);put_json(teacher_manifest,dict(proof,sha256=sha256(teacher_file)));print('teacher CPU seconds',round(time.monotonic()-t,1),flush=True)
    ix,summary=chosen(rows,margins,c)
    audit.update(summary,teacher_provenance=proof,selected_id_hash=digest([rows[j][0] for j in ix]),min_pairs=c['min_pairs'])
    put_json(a.out/'audit.json',audit);print('CAD train audit', {k:v for k,v in audit.items() if k!='teacher_provenance'},flush=True)
    if len(ix)<c['min_pairs']:
        put_json(a.out/'insufficient.json',dict(reason='Training-only feasibility threshold not met; do not run or open dev',audit=audit))
        return None
    return [rows[i] for i in ix]


def make_plan(n,rootn,s,e,c):
    r=np.random.default_rng(s*65537+e)
    steps=max(c['minimum_steps_per_epoch'],math.ceil(n/c['batch_pairs']))
    if steps*c['root_batch']>rootn or c['batch_pairs']>n:raise ValueError('Training plan cannot sample without replacement in batch')
    roots=r.choice(rootn,steps*c['root_batch'],replace=False)
    for j in range(steps):
        yield r.choice(n,c['batch_pairs'],replace=False),roots[j*c['root_batch']:(j+1)*c['root_batch']]


def train(a,n,s,c,p,q,root,internal):
    d=a.out/f'{n}-{s}';d.mkdir(exist_ok=True);done=d/'done.json'
    if done.exists():
        r=get_json(done)
        if hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Completed CAD bundle changed')
        print('skip completed',n,s,flush=True);return r
    seed_all(s);m,_,meta=load_bundle(a.base);optim=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.02)
    resume=d/'resume.pt';e0=j0=0;prev=0.;hist=[];sums=torch.zeros(3,dtype=torch.float64)
    if resume.exists():
        z=torch.load(resume,map_location='cpu',weights_only=True);m.load_state_dict(z['model']);optim.load_state_dict(z['opt']);torch.random.set_rng_state(z['rng']);e0=z['epoch'];j0=z['step'];prev=z['seconds'];hist=z['history'];sums=z['sums'];del z
        print('resume',n,s,e0,j0,flush=True)
    start=time.monotonic()
    def persist(e,j):checkpoint(resume,dict(model=m.state_dict(),opt=optim.state_dict(),rng=torch.random.get_rng_state(),epoch=e,step=j,history=hist,seconds=prev+time.monotonic()-start,sums=sums))
    for e in range(e0,c['epochs']):
        m.train(); plan=list(make_plan(len(p),len(root),s,e,c))
        for j,(ci,ri) in enumerate(plan):
            if e==e0 and j<j0:continue
            examples=[p[x] for x in ci]+[q[x] for x in ci]+[root[x] for x in ri];k=len(ci)
            x,mask,y=tensor_batch(examples,list(range(len(examples))));optim.zero_grad(set_to_none=True);z=m(x,mask)
            assert bool((y[:k]==1).all() and (y[k:2*k]==0).all())
            zp,zn=z[:k],z[k:2*k]; pm=zp[:,1]-zp[:,0];nm=zn[:,1]-zn[:,0]
            if n=='stratum-shuffled':nm=nm[shifted(k,s+e*179+j*883)]
            rank=F.softplus(c['rank_margin']-(pm-nm)).mean(); pair=F.cross_entropy(z[:2*k],y[:2*k],label_smoothing=c['label_smoothing']);ce=F.cross_entropy(z[2*k:],y[2*k:],label_smoothing=c['label_smoothing'])
            loss=ce+c['pair_ce']*pair+c['rank_weight']*rank
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite CAD training loss')
            loss.backward();nnorm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not bool(torch.isfinite(nnorm)):raise FloatingPointError('Nonfinite gradient norm')
            optim.step();sums+=torch.as_tensor([ce.item(),pair.item(),rank.item()])
            if (j+1)%c['checkpoint_every']==0:persist(e,j+1)
        hist.append(dict(epoch=e+1,steps=len(plan),loss_components=(sums/len(plan)).tolist()));sums.zero_();persist(e+1,0);print(n,s,'epoch',e+1,flush=True)
    internal_stats=stats(predict(m,internal,64),internal);save(d/'bundle',m,a.base,dict(meta,research=dict(stage='SST dev-only; CAD human edits + weak sentence targets',arm=n,seed=s)))
    r=dict(arm=n,seed=s,history=hist,internal=internal_stats,seconds=prev+time.monotonic()-start,bundle_sha256=hashes(d/'bundle'));put_json(done,r);print('complete',n,s,internal_stats,flush=True);return r


def lock(a):
    if any('test' in p.name.lower() for p in a.data.rglob('*') if p.is_file()):raise ValueError('No test file permitted')
    if a.cad.name!='train_paired.tsv' or a.imdb_train.name!='train-00000-of-00001.parquet':raise ValueError('Only verified train partitions permitted')
    if hashes(a.base)!=get_json(a.base_config)['base_model']:raise ValueError('Unexpected incumbent weights')
    c=get_json(a.config)
    if sha256(a.cad)!=c['train_pairs_sha256'] or sha256(a.license)!=c['license_sha256']:raise ValueError('Pinned CAD material changed')
    return dict(config=sha256(a.config),prior=sha256(a.prior_config),base=hashes(a.base),cad=sha256(a.cad),cad_source=c['source_revision'],license=sha256(a.license),imdb_train=sha256(a.imdb_train),
        source={n:sha256(Path(__file__).with_name(n)) for n in ('research_cad.py','research_cad_extract.py','research_local_order.py','research_imdb.py','repr_data.py','repr_model.py','kd_cache.py','model.py','repr_train.py')},
        corpus={str(p.relative_to(a.data)):sha256(p) for p in a.data.rglob('*') if p.is_file()})


def fit(a,c,pri):
    if (a.out/'freeze.json').exists():raise ValueError('Already frozen')
    _,r,i,dv,x,_=inputs(a.data,pri); pairs=fit_corpus(a,c,pri,r,i,dv,x)
    if pairs is None:return
    m,tok,meta=load_bundle(a.base); del m
    length=meta['max_len'];n=len(pairs)
    p=encode(tok,[Row(g,x,1) for g,x,y,s in pairs],length); q=encode(tok,[Row(g,y,0) for g,x,y,s in pairs],length)
    r=encode(tok,r,length); internal=encode(tok,i,length)
    if len(p)!=n or len(q)!=n:raise ValueError('Pair alignment changed')
    for s in c['seeds']:
        for name in c['arms']:train(a,name,s,c,p,q,r,internal)


def freeze(a,c,l):
    if (a.out/'freeze.json').exists() or (a.out/'insufficient.json').exists():raise ValueError('Already frozen or insufficient training data')
    all_=[]
    for s in c['seeds']:
        for n in c['arms']:
            d=a.out/f'{n}-{s}';r=get_json(d/'done.json')
            if r['arm']!=n or r['seed']!=s or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Arm identity changed')
            all_.append(r)
    n=select(all_); put_json(a.out/'freeze.json',dict(lock=l,arms=all_,nomination=dict(arm=n['arm'],seed=n['seed'],internal=n['internal']),audit_sha256=sha256(a.out/'audit.json'),original_test_opened=False))
    print('frozen',n['arm'],n['seed'],flush=True)


def dev(a,c,pri,l):
    fr=a.out/'freeze.json'; f=get_json(fr); marker=a.out/'dev-opened.json'
    if f['lock']!=l or f['audit_sha256']!=sha256(a.out/'audit.json') or marker.exists():raise ValueError('Freeze rejected or dev already opened')
    for r in f['arms']:
        if hashes(a.out/f"{r['arm']}-{r['seed']}"/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen checkpoint changed')
    put_json(marker,dict(freeze_sha256=sha256(fr),original_test_opened=False))
    _,_,_,rows,_,_=inputs(a.data,pri);base,tok,meta=load_bundle(a.base);d=encode(tok,rows,meta['max_len']);y=np.asarray([r.label for r in rows]); group=np.asarray([key(r.text) for r in rows]);z=predict(base,d,64); del base
    cols={'overall':np.arange(len(d)), 'negation':np.array([i for i,r in enumerate(rows) if NEG.search(r.text)]), 'contrast':np.array([i for i,r in enumerate(rows) if CON.search(r.text)])}
    out=defaultdict(list);correct=defaultdict(list)
    for r in f['arms']:
        n=r['arm'];m,_,_=load_bundle(a.out/f"{n}-{r['seed']}"/'bundle');p=predict(m,d,64);del m
        out[n].append(dict(seed=r['seed'],seconds=r['seconds'],slices={k:stats(p,d,v) for k,v in cols.items()}));correct[n].append((p.argmax(1).numpy()==y).astype(float))
    dif=np.asarray(correct[c['arms'][1]])-np.asarray(correct[c['arms'][0]])
    result=dict(nomination=f['nomination'],arms=out,initial={k:stats(z,d,v) for k,v in cols.items()},
                authentic_minus_shuffled={k:interval(dif[:,v],group[v],10000,3910) for k,v in cols.items()},max_rss_mib=rss_mb(),original_test_opened=False)
    put_json(a.out/'report.json',result);print(result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('fit','freeze','dev'))
    for n in ('data','base','cad','license','imdb-train','teacher','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-cad-v1.json'))
    p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--base-config',type=Path,default=Path('configs/research-sst-local-order-v1.json'))
    a=p.parse_args();cpu(1);a.out.mkdir(parents=True,exist_ok=True);c=get_json(a.config);pri=get_json(a.prior_config);l=lock(a);p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=l:raise ValueError('Locked CAD protocol changed')
    else:
        if a.phase!='fit':raise ValueError('Need fit before freeze/dev')
        put_json(p,l)
    if a.phase=='fit':fit(a,c,pri)
    if a.phase=='freeze':freeze(a,c,l)
    if a.phase=='dev':dev(a,c,pri,l)


if __name__=='__main__':main()

"""Matched train-only unlabeled sampling: confident teacher, difficult student."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import sha256
from .kd_cache import digest, teacher_tokens
from .model import load_bundle
from .repr_aux import choose_snippets
from .repr_data import bind, inputs, shards
from .repr_train import save
from .research_confidence import selections as previous_selections
from .research_local_order import CON, NEG, encode, interval, predict, select, stats
from .research_ordinal import checkpoint
from .scratch_data import key
from .scratch_plus import hashes, tensor_batch
from .util import cpu, get_json, put_json, seed_all, rss_mb


def select_pool(rows, seq, teacher, learner, previous, cfg):
    if len(rows)!=len(seq) or len(rows)!=len(teacher) or len(rows)!=len(learner):
        raise ValueError('Wrong unlabeled alignments')
    if not np.isfinite(teacher).all() or not np.isfinite(learner).all():
        raise ValueError('Nonfinite unlabeled margins')
    strata=defaultdict(list); selected=[[],[]]; tallies=[]
    for i,m in enumerate(teacher):
        if abs(m)<cfg['minimum_teacher_margin']:continue
        label=(int(m>0),sum(len(seq[i])>n for n in cfg['length_bins']),
               int(sum(abs(m)>=t for t in cfg['margin_bins'])),bool(NEG.search(rows[i].text) or CON.search(rows[i].text)),i in previous)
        strata[label].append(i)
    aligned=np.sign(teacher)*learner
    for g,ls in sorted(strata.items()):
        n=math.floor(cfg['take_fraction_per_stratum']*len(ls))
        if n==0:continue
        tie=lambda i:digest([cfg['selection_seed'],rows[i].id])
        r=sorted(ls,key=tie)[:n];h=sorted(ls,key=lambda i:(aligned[i],tie(i)))[:n]
        selected[0].extend(r);selected[1].extend(h)
        tallies.append(dict(stratum=g,pool=len(ls),per_arm=n,random_aligned=float(aligned[r].mean()),hard_aligned=float(aligned[h].mean()),
                            random_teacher_mean=float(np.abs(teacher[r]).mean()),hard_teacher_mean=float(np.abs(teacher[h]).mean())))
    return [sorted(s) for s in selected],tallies


def armspec(a,c,pri):
    paths=['research_hardteach.py','research_local_order.py','research_confidence.py','repr_aux.py','repr_data.py','kd_cache.py','model.py','repr_model.py','repr_train.py']
    if any('test' in p.name.lower() for p in a.data.rglob('*') if p.is_file()):raise ValueError('No test file permitted')
    if any('test' in p.name.lower() for p in a.unlabeled.rglob('*') if p.is_file()):raise ValueError('Only unlabeled archive allowed')
    if hashes(a.base)!=get_json(a.base_config)['base_model']:raise ValueError('Unexpected incumbent weights')
    af=get_json(a.prior_run/'aux-features.json');rf=get_json(a.prior_run/'features.json');am=a.prior_run/'aux-features'
    if sha256(am/'manifest.json')!=af['manifest_sha256']:raise ValueError('Auxiliary cache manifest changed')
    return dict(config=sha256(a.config),prior=sha256(a.prior_config),aux=sha256(a.prior_aux),confidence=sha256(a.confidence_config),
                source={n:sha256(Path(__file__).with_name(n)) for n in paths},base=hashes(a.base),cache=af['manifest_sha256'],
                unsup={p.name:sha256(p) for p in a.unlabeled.iterdir() if p.is_file()},
                corpus={str(p.relative_to(a.data)):sha256(p) for p in a.data.rglob('*') if p.is_file()})


def pool(a, c, pri, tok, m, exclusions):
    rows=choose_snippets(a.unlabeled,exclusions,get_json(a.prior_aux)); seq=teacher_tokens(tok,rows,pri['max_length'])
    am=a.prior_run/'aux-features'; spec=get_json(a.prior_run/'features.json')['tokenization']
    parts=shards(am,bind(rows,seq,spec,pri),seq,pri)
    z=np.concatenate([np.asarray(j[2]) for j in parts]); del parts
    t=z[:,1]-z[:,0]; data=[(x,0) for x in seq]
    p=a.out/'student-pool.npy'; provenance=dict(base=hashes(a.base),row_sha256=digest([(r.id,r.text) for r in rows]),token_sha256=digest(seq))
    if p.exists():
        pp=get_json(a.out/'student-pool.json')
        if pp!=dict(provenance,sha256=sha256(p)):raise ValueError('Frozen pool predictions changed')
        v=np.load(p,allow_pickle=False)
    else:
        v=predict(m,data,64).numpy(); temporary=p.with_suffix('.tmp')
        with temporary.open('wb') as f:np.save(f,v,allow_pickle=False)
        temporary.replace(p); put_json(a.out/'student-pool.json',dict(provenance,sha256=sha256(p)))
    if v.shape!=z.shape:raise ValueError('Wrong student logits shape')
    previous,_=previous_selections(rows,seq,t,get_json(a.confidence_config))
    selections,tallies=select_pool(rows,seq,t,v[:,1]-v[:,0],set(previous[1]),c)
    summary=dict(pool=len(rows),retained_high_confidence=int((np.abs(t)>=c['minimum_teacher_margin']).sum()),
        per_arm=len(selections[0]),overlap=len(set(selections[0])&set(selections[1])), prior_high_confidence=len(previous[1]),
        strata=tallies,id_hashes=[digest([rows[j].id for j in i]) for i in selections],
        mean_signed_base_margin=[float((np.sign(t[i])*(v[i,1]-v[i,0])).mean()) for i in selections],
        disagreement_count=[int((((v[:,1]-v[:,0])>0)!= (t>0))[i].sum()) for i in selections],
        original_test_opened=False)
    if len(selections[0])!=len(selections[1]) or not selections[0]:raise ValueError('Empty or unmatched auxiliary arms')
    print('aux audit', {k:v for k,v in summary.items() if k!='strata'},flush=True)
    return data,torch.from_numpy(t),selections,summary


def train(a, name, s, c, r, internal, data, t, cohort):
    d=a.out/f'{name}-{s}';d.mkdir(exist_ok=True);done=d/'done.json'
    if done.exists():
        q=get_json(done)
        if hashes(d/'bundle')!=q['bundle_sha256']:raise ValueError('Completed hardteach bundle changed')
        print('skip completed',name,s,flush=True);return q
    seed_all(s);m,_,meta=load_bundle(a.base);opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    resume=d/'resume.pt';e0=0;j0=0;previous=0.;hist=[];total=torch.zeros(2,dtype=torch.float64)
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True);m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['rng']);e0=state['epoch'];j0=state['step'];previous=state['seconds'];hist=state['history'];total=state['loss'];del state
        print('resume',name,s,e0,j0,flush=True)
    start=time.monotonic();temp=c['cached_teacher_temp'];cap=c['cached_teacher_margin_cap']
    def persist(e,j):
        checkpoint(resume,dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),epoch=e,step=j,seconds=previous+time.monotonic()-start,history=hist,loss=total))
    for e in range(e0,c['epochs']):
        m.train();rng=np.random.default_rng(s*65537+e); order=rng.permutation(cohort);steps=math.ceil(len(cohort)/c['batch_aux']); roots=rng.choice(len(r),size=steps*c['roots_per_step'],replace=False)
        for j in range(steps):
            if e==e0 and j<j0:continue
            aux=order[j*c['batch_aux']:(j+1)*c['batch_aux']];ri=roots[j*c['roots_per_step']:(j+1)*c['roots_per_step']]
            rows=[data[k] for k in aux]+[r[k] for k in ri];x,mask,y=tensor_batch(rows,list(range(len(rows))))
            opt.zero_grad(set_to_none=True);z=m(x,mask);n=len(aux)
            yy=t[aux].clamp(-cap,cap); logits=torch.stack((-yy/2,yy/2),dim=-1)
            kl=(temp*temp)*F.kl_div(F.log_softmax(z[:n]/temp,1),F.softmax(logits/temp,1),reduction='batchmean')
            ce=F.cross_entropy(z[n:],y[n:],label_smoothing=c['label_smoothing']);loss=ce+c['aux_weight']*kl
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite hardteach training loss')
            loss.backward(); nnorm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not bool(torch.isfinite(nnorm)):raise FloatingPointError('Nonfinite gradient norm')
            opt.step();total+=torch.as_tensor([ce.item(),kl.item()])
            if (j+1)%c['checkpoint_every']==0:persist(e,j+1)
        hist.append(dict(epoch=e+1,steps=steps,mean_losses=(total/steps).tolist()));total.zero_();persist(e+1,0);print(name,s,'epoch',e+1,flush=True)
    score=stats(predict(m,internal,64),internal)
    save(d/'bundle',m,a.base,dict(meta,research=dict(stage='SST dev-only matched teacher/student disagreement', arm=name,seed=s)))
    q=dict(arm=name,seed=s,seconds=previous+time.monotonic()-start,internal=score,history=hist,bundle_sha256=hashes(d/'bundle'));put_json(done,q);print('done',name,s,score,flush=True);return q


def phase_fit(a,c,pri):
    if (a.out/'freeze.json').exists():raise ValueError('Already frozen')
    _,roots,internal,dev,expanded,_=inputs(a.data,pri); exclusions={key(x.text) for x in expanded+internal+dev}
    m,tok,meta=load_bundle(a.base); max_len=meta['max_len']
    ds,t,sel,audit=pool(a,c,pri,tok,m,exclusions);del m
    put_json(a.out/'audit.json',audit);r=encode(tok,roots,max_len);i=encode(tok,internal,max_len)
    for s in c['seeds']:
        for name,cohort in zip(c['arms'],sel):train(a,name,s,c,r,i,ds,t,cohort)


def phase_freeze(a,c,l):
    path=a.out/'freeze.json'
    if path.exists():raise ValueError('Freeze exists')
    runs=[]
    for s in c['seeds']:
        for n in c['arms']:
            d=a.out/f'{n}-{s}';r=get_json(d/'done.json')
            if r['arm']!=n or r['seed']!=s or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Arm identity changed')
            runs.append(r)
    n=select(runs)
    put_json(path,dict(lock=l,arms=runs,nomination=dict(arm=n['arm'],seed=n['seed'],internal=n['internal']),audit_sha256=sha256(a.out/'audit.json'),original_test_opened=False))
    print('frozen',n['arm'],n['seed'],flush=True)


def phase_dev(a,c,pri,l):
    freeze=get_json(a.out/'freeze.json');marker=a.out/'dev-opened.json'
    if freeze['lock']!=l or freeze['audit_sha256']!=sha256(a.out/'audit.json') or marker.exists():raise ValueError('Missing/mismatched freeze or dev already opened')
    for arm in freeze['arms']:
        if hashes(a.out/f"{arm['arm']}-{arm['seed']}"/'bundle')!=arm['bundle_sha256']:raise ValueError('Frozen bundle changed')
    put_json(marker,dict(freeze_sha256=sha256(a.out/'freeze.json'),original_test_opened=False))
    _,_,_,rows,_,_=inputs(a.data,pri);base,tok,meta=load_bundle(a.base);d=encode(tok,rows,meta['max_len']);y=np.asarray([r.label for r in rows]); group=np.asarray([key(r.text) for r in rows]);z=predict(base,d,64); del base
    out=defaultdict(list);correct=defaultdict(list)
    for r in freeze['arms']:
        n=r['arm']; m,_,_=load_bundle(a.out/f"{n}-{r['seed']}"/'bundle'); p=predict(m,d,64)
        out[n].append(dict(seed=r['seed'],seconds=r['seconds'],dev=stats(p,d))); correct[n].append((p.argmax(1).numpy()==y).astype(float));del m
    contrasts=dict(disagreement_minus_random=interval(np.asarray(correct[c['arms'][1]])-np.asarray(correct[c['arms'][0]]),group,10000,3130))
    root=(z.argmax(1).numpy()==y).astype(float)
    for n in c['arms']:
        contrasts[n+'_minus_initial']=interval(np.asarray(correct[n])-root, group,10000,3130)
    result=dict(nomination=freeze['nomination'],arms=out,initial=stats(z,d),contrasts=contrasts,max_rss_mib=rss_mb(),original_test_opened=False)
    put_json(a.out/'report.json',result);print(result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('fit','freeze','dev'))
    for n in ('data','base','unlabeled','prior-run','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-hardteach-v1.json'))
    p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--prior-aux',type=Path,default=Path('configs/repr-auxiliary.json'))
    p.add_argument('--confidence-config',type=Path,default=Path('configs/research-sst-confidence-v1.json'))
    p.add_argument('--base-config',type=Path,default=Path('configs/research-sst-local-order-v1.json'))
    a=p.parse_args();cpu(1);a.out.mkdir(parents=True,exist_ok=True);c=get_json(a.config);pri=get_json(a.prior_config);l=armspec(a,c,pri);f=a.out/'lock.json'
    if f.exists():
        if get_json(f)!=l:raise ValueError('Protocol or inputs changed')
    else:
        if a.phase!='fit':raise ValueError('Need fit before freeze/dev')
        put_json(f,l)
    if a.phase=='fit':phase_fit(a,c,pri)
    if a.phase=='freeze':phase_freeze(a,c,l)
    if a.phase=='dev':phase_dev(a,c,pri,l)


if __name__=='__main__':main()

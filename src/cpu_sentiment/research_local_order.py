"""Train/dev-only local order study, with resumable arms and pre-dev nomination."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import Row, sha256
from .kd_cache import teacher_tokens, digest
from .local_order_model import KIND, LocalOrderTransformer
from .model import load_bundle
from .repr_data import inputs
from .repr_train import save
from .research_ordinal import checkpoint
from .research_tree_audit import prepare
from .scratch_data import key
from .scratch_plus import hashes, tensor_batch
from .util import cpu, get_json, put_json, seed_all, rss_mb

NEG = re.compile(r"(?:\b(?:not|never|no|neither|nor|hardly|cannot|without)\b|n\s*['’]\s*t\b)", re.I)
CON = re.compile(r"\b(?:but|however|although|though|yet|despite|nevertheless|nonetheless)\b", re.I)


def encode(tok, rows, length):
    return list(zip(teacher_tokens(tok, rows, length), [r.label for r in rows]))


@torch.inference_mode()
def predict(model, rows, batch):
    model.eval()
    out = []
    for start in range(0, len(rows), batch):
        ind = list(range(start, min(start+batch, len(rows))))
        x, mask, _ = tensor_batch(rows, ind)
        out.append(model(x, mask))
    return torch.cat(out, dim=0)


def stats(logits, rows, indices=None):
    y = torch.as_tensor([v for _, v in rows])
    if indices is not None:
        logits, y = logits[indices], y[indices]
    return dict(n=len(y), correct=int((logits.argmax(1)==y).sum()),
                accuracy=float((logits.argmax(1)==y).double().mean()), ce=float(F.cross_entropy(logits,y)))


def plan(seed, epoch, r, pairs, cfg):
    rng = np.random.default_rng(seed * 65537 + epoch)
    pair_order = rng.permutation(pairs)
    count = (pairs+cfg['batch_pairs']-1)//cfg['batch_pairs']
    plus = rng.choice(r, count*cfg['roots_per_step'], replace=False)
    for j in range(count):
        yield (pair_order[j*cfg['batch_pairs']:(j+1)*cfg['batch_pairs']],
               plus[j*cfg['roots_per_step']:(j+1)*cfg['roots_per_step']])


def fit_arm(name, seed, meta, base_state, source, p, c, r, i, anchor, cfg, d):
    done, state = d/'done.json', d/'resume.pt'
    d.mkdir(exist_ok=True)
    if done.exists():
        got = get_json(done)
        if hashes(d/'bundle') != got['bundle_sha256']:
            raise ValueError(f'{name}, {seed}: completed bundle changed')
        print('skip completed', name, seed, flush=True)
        return got
    seed_all(seed)
    arch = dict(meta['arch'])
    if name == 'replay':
        from .repr_model import WordPieceTransformer
        m = WordPieceTransformer(**arch)
        m.load_state_dict(base_state)
        new, backbone = [], list(m.parameters())
        bundle_meta = dict(meta)
    else:
        arch.update(adapter_width=cfg['adapter_width'], order=name)
        m = LocalOrderTransformer(**arch)
        k = m.load_state_dict(base_state, strict=False)
        if set(k.missing_keys) != {'local_in.weight','local_in.bias','local_out.weight'} or k.unexpected_keys:
            raise ValueError(f'Incompatible starting weights: {k}')
        new = [v for n,v in m.named_parameters() if n.startswith('local_')]
        backbone = [v for n,v in m.named_parameters() if not n.startswith('local_')]
        bundle_meta = dict(meta, arch=arch, kind=KIND)
    param_groups=[dict(params=backbone,lr=cfg['base_lr'])]
    if new: param_groups.append(dict(params=new,lr=cfg['adapter_lr']))
    opt = torch.optim.AdamW(param_groups,weight_decay=cfg['weight_decay'])
    seed_all(seed + 9959)  # Reset randomness after the extra adapter initialization.
    e0,j0,spent,h=0,0,0.,[]
    if state.exists():
        sd=torch.load(state,map_location='cpu',weights_only=True)
        m.load_state_dict(sd['model']); opt.load_state_dict(sd['optimizer'])
        torch.random.set_rng_state(sd['rng'])
        e0,j0,spent,h=sd['epoch'],sd['step'],sd['seconds'],sd['history']
        print('resume',name,seed,e0,j0,flush=True)
    t=time.monotonic(); total=torch.zeros(3,dtype=torch.float64); temp=cfg['anchor_temperature']
    if state.exists():
        total=sd['loss_sum']; del sd
    def persist(e,j):
        checkpoint(state,dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),
                              epoch=e,step=j,seconds=spent+time.monotonic()-t,history=h,loss_sum=total))
    for e in range(e0,cfg['epochs']):
        m.train(); steps=list(plan(seed,e,len(r),len(p),cfg))
        for j,(pi,ri) in enumerate(steps):
            if e==e0 and j<j0:continue
            # Single combined attention pass gives all arms the same padded batch and dropout draws.
            examples=[p[k] for k in pi]+[c[k] for k in pi]+[r[k] for k in ri]
            ids,mask,y=tensor_batch(examples,list(range(len(examples))))
            opt.zero_grad(set_to_none=True); z=m(ids,mask); n=len(pi)
            pz,cz,rz=z[:n],z[n:2*n],z[2*n:]; py=y[:n]
            if not torch.equal(py,1-y[n:2*n]):raise ValueError('Invalid training polarity pair')
            pair_loss=F.cross_entropy(z[:2*n],y[:2*n],label_smoothing=cfg['label_smoothing'])
            margin=(pz[:,1]-pz[:,0]-cz[:,1]+cz[:,0])*(2*py-1)
            rank=F.softplus(cfg['ranking_margin']-margin).mean()
            root=F.cross_entropy(rz,y[2*n:],label_smoothing=cfg['label_smoothing'])
            kl=F.kl_div(F.log_softmax(rz/temp,1),F.softmax(anchor[ri]/temp,1),reduction='batchmean')*(temp*temp)
            root=(1-cfg['root_anchor_weight'])*root+cfg['root_anchor_weight']*kl
            loss=root+cfg['pair_weight']*pair_loss+cfg['ranking_weight']*rank
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite local-order training loss')
            loss.backward();nn_norm=torch.nn.utils.clip_grad_norm_(m.parameters(),cfg['grad_clip'])
            if not bool(torch.isfinite(nn_norm)):raise FloatingPointError('Nonfinite gradient norm')
            opt.step()
            total+=torch.as_tensor([root.item(),pair_loss.item(),rank.item()])
            if (j+1)%cfg['checkpoint_every']==0:persist(e,j+1)
        h.append(dict(epoch=e+1,steps=len(steps),loss_components=(total/len(steps)).tolist()))
        total.zero_();persist(e+1,0)
        print(name,seed,'epoch',e+1,'seconds',round(spent+time.monotonic()-t,1),flush=True)
    internal=stats(predict(m,i,64),i)
    params=sum(v.numel() for v in m.parameters())
    save(d/'bundle',m,source,dict(bundle_meta,research=dict(stage='SST dev-only matched local order',arm=name,seed=seed)))
    got=dict(arm=name,seed=seed,params=params,history=h,internal=internal,seconds=spent+time.monotonic()-t,
             bundle_sha256=hashes(d/'bundle'))
    put_json(done,got);print('complete',name,seed,internal,flush=True);return got


def verify_or_lock(a,cfg):
    if any('test' in p.name.lower() for p in a.data.rglob('*') if p.is_file()):
        raise ValueError('Test file in training directory')
    if hashes(a.base)!=cfg['base_model']:raise ValueError('Incorrect starting checkpoint')
    ident=dict(config=sha256(a.config),tree_config=sha256(a.tree_config),prior=sha256(a.prior_config),
        trees=[sha256(a.tree_a),sha256(a.tree_b)],data={str(p.relative_to(a.data)):sha256(p) for p in a.data.rglob('*') if p.is_file()},
        code={name:sha256(Path(__file__).with_name(name)) for name in ('research_local_order.py','local_order_model.py','model.py','research_tree_audit.py','repr_data.py','scratch_data.py','repr_train.py','repr_model.py')},initial=cfg['base_model'])
    l=a.out/'lock.json'
    if l.exists():
        if get_json(l)!=ident:raise ValueError('Local-order protocol changed')
    else:
        if a.phase!='fit':raise ValueError('Need a locked fit before freeze/dev')
        put_json(l,ident)
    return ident


def fit(a,cfg,prior):
    if (a.out/'freeze.json').exists():raise ValueError('Cannot train after freeze')
    pair_rows,audit=prepare(a.data,a.tree_a,a.tree_b,get_json(a.tree_config),prior)
    _, roots, internal, _, _, _=inputs(a.data,prior)
    m,tok,meta=load_bundle(a.base);length=meta['max_len']; state=m.state_dict()
    p=encode(tok,[Row(str(k),x,int(y>2)) for k,x,_,y,_ in pair_rows],length)
    c=encode(tok,[Row(str(k),x,int(y>2)) for k,_,x,_,y in pair_rows],length)
    r=encode(tok,roots,length);i=encode(tok,internal,length)
    anchor=predict(m,r,64);del m
    put_json(a.out/'audit.json',dict(tree=audit,roots=len(r),internal=len(i),arm_order=cfg['arms'],seeds=cfg['seeds'],max_length=length,
        train_internal_text_overlap=len({key(x.text) for x in roots}&{key(x.text) for x in internal}),original_test_opened=False))
    for seed in cfg['seeds']:
        for name in cfg['arms']:
            fit_arm(name,seed,meta,state,a.base,p,c,r,i,anchor,cfg,a.out/f'{name}-{seed}')
    print('all arms complete; next freeze, then dev',flush=True)


def select(results):
    return min(enumerate(results),key=lambda v:(-v[1]['internal']['accuracy'],v[1]['internal']['ce'],v[0]))[1]


def freeze(a,cfg,lock):
    f=a.out/'freeze.json'
    if f.exists():raise ValueError('Freeze already exists')
    all_=[]
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            d=a.out/f'{arm}-{seed}'
            x=get_json(d/'done.json')
            if x['seed']!=seed or x['arm']!=arm or hashes(d/'bundle')!=x['bundle_sha256']:
                raise ValueError('Arm identity or frozen weights changed')
            all_.append(x)
    pick=select(all_)
    put_json(f,dict(lock=lock,arms=all_,nomination={'arm':pick['arm'],'seed':pick['seed'],'internal':pick['internal']},
                    audit_sha256=sha256(a.out/'audit.json'),original_test_opened=False))
    print('Frozen nomination',pick['arm'],pick['seed'],pick['internal'],flush=True)


def interval(delta, group, draws, seed):
    """Signed correctness differences across paired seeds × normalized text groups."""
    _, inv=np.unique(np.asarray(group),return_inverse=True)
    count=np.bincount(inv); table=np.stack([np.bincount(inv,weights=x) for x in delta])
    rng=np.random.default_rng(seed); val=[]
    for _ in range(0,draws,100):
        n=min(100,draws-len(val));r=rng.integers(0,len(delta),(n,len(delta)))
        c=rng.integers(0,len(count),(n,len(count)))
        tot=table[r[:,:,None],c[:,None,:]].sum(axis=(1,2)); denom=len(delta)*count[c].sum(1)
        val.extend((tot/denom).tolist())
    lo,hi=np.quantile(val,[.025,.975]); return dict(mean_pp=100*float(delta.mean()),low_pp=100*float(lo),high_pp=100*float(hi),draws=draws,groups=len(count))


def dev(a,cfg,prior,lock):
    f=a.out/'freeze.json'; frozen=get_json(f)
    if frozen['lock']!=lock or frozen['audit_sha256']!=sha256(a.out/'audit.json'):
        raise ValueError('Freeze provenance mismatch')
    for arm in frozen['arms']:
        if hashes(a.out/f"{arm['arm']}-{arm['seed']}"/'bundle')!=arm['bundle_sha256']:
            raise ValueError('Arm changed after freeze')
    marker=a.out/'dev-opened.json'; out=a.out/'report.json'
    if marker.exists() or out.exists():raise ValueError('Dev scoring already started; inspect existing report')
    put_json(marker,dict(freeze_sha256=sha256(f),original_test_opened=False))
    _,_,_,rows,_,_=inputs(a.data,prior); baseline,tok,meta=load_bundle(a.base)
    d=encode(tok,rows,meta['max_len']);gold=np.asarray([y for _,y in d]); baseline_z=predict(baseline,d,64)
    idx={'overall':np.arange(len(d)), 'negation':np.array([j for j,r in enumerate(rows) if NEG.search(r.text)]),
         'contrast':np.array([j for j,r in enumerate(rows) if CON.search(r.text)]),
         'long_21_plus':np.array([j for j,r in enumerate(rows) if len(r.text.split())>=21])}
    outcomes=defaultdict(list); correct=defaultdict(list)
    for arm in frozen['arms']:
        name=arm['arm'];m,_,_=load_bundle(a.out/f"{name}-{arm['seed']}"/'bundle');z=predict(m,d,64)
        outcomes[name].append(dict(seed=arm['seed'],params=arm['params'],seconds=arm['seconds'],
            slices={k:stats(z,d,v) for k,v in idx.items()}))
        correct[name].append((z.argmax(1).numpy()==gold).astype(float))
    contrasts={}; group=np.asarray([key(r.text) for r in rows]); base=np.broadcast_to((baseline_z.argmax(1).numpy()==gold).astype(float),(len(cfg['seeds']),len(rows)))
    for lhs,rhs in [('signed','symmetric'),('signed','replay'),('symmetric','replay'),('replay','initial'),('signed','initial'),('symmetric','initial')]:
        t=np.asarray(correct[lhs])-(base if rhs=='initial' else np.asarray(correct[rhs]))
        contrasts[f'{lhs}_minus_{rhs}']={k:interval(t[:,v],group[v],cfg['bootstrap_draws'],cfg['bootstrap_seed']) for k,v in idx.items()}
    result=dict(nomination=frozen['nomination'],initial={k:stats(baseline_z,d,v) for k,v in idx.items()},arms=outcomes,contrasts=contrasts,
                max_rss_mib=rss_mb(),original_test_opened=False)
    put_json(out,result)
    for name,rs in outcomes.items(): print(name,[(z['seed'],z['slices']['overall']['correct']) for z in rs],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('fit','freeze','dev'))
    for name in ('data','tree-a','tree-b','base','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-local-order-v1.json'))
    p.add_argument('--tree-config',type=Path,default=Path('configs/research-sst-tree-v1.json'))
    p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    a=p.parse_args();cpu(1);a.out.mkdir(parents=True,exist_ok=True)
    cfg=get_json(a.config);prior=get_json(a.prior_config);lock=verify_or_lock(a,cfg)
    if a.phase=='fit':fit(a,cfg,prior)
    if a.phase=='freeze':freeze(a,cfg,lock)
    if a.phase=='dev':dev(a,cfg,prior,lock)


if __name__=='__main__':main()

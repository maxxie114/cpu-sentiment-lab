"""CPU representation-transfer study with matched controls and a sealed secondary evaluation."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .data import HASHES,SOURCE,fetch_files,load_split,sha256
from .kd import paired, student_predict, summary
from .kd_cache import ASSETS,digest,teacher_tokens
from .model import load_bundle
from .repr_data import Targets,binary_read,bind,inputs,shards
from .repr_aux import make_aux
from .scratch_data import key
from .repr_model import KIND,FeatureHead,WordPieceTransformer,distill_loss,read_tokenizer
from .scratch_plus import batches,hashes,tensor_batch
from .util import cpu,get_json,put_json,rss_mb,seed_all


def utc():
    return datetime.now(timezone.utc).isoformat()


def lock_inputs(config,aux_config):
    src=Path(__file__).parent
    names=('repr_train.py','repr_data.py','repr_aux.py','repr_model.py','model.py','kd.py','kd_cache.py','data.py','scratch_data.py','scratch_plus.py','util.py')
    return dict(config=sha256(config),aux_config=sha256(aux_config),sources={n:sha256(src/n) for n in names})


def init(cfg,seed):
    seed_all(seed)
    model=WordPieceTransformer(**cfg['arch'])
    head=FeatureHead(cfg['arch']['width'],cfg['feature_width'])
    return model,head


def save(path,model,tok_dir,metadata):
    path.mkdir(parents=True,exist_ok=True)
    if not (path/'vocab.txt').is_file():
        shutil.copyfile(tok_dir/'vocab.txt',path/'vocab.txt')
    if sha256(path/'vocab.txt')!=ASSETS['vocab.txt']:
        raise ValueError('Bad student WordPiece vocabulary')
    put_json(path/'model.json',metadata)
    tmp=path/'model.tmp'
    save_file({k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()},str(tmp))
    tmp.replace(path/'model.safetensors')


def evaluate(model,data,batch):
    model.eval()
    loss=0.
    out=[]
    with torch.inference_mode():
        for ix in batches(data,batch):
            ids,mask,y=tensor_batch(data,ix)
            pred=model(ids,mask)
            loss+=F.cross_entropy(pred,y,reduction='sum').item()
            out.extend(pred.argmax(-1).tolist())
    return dict(summary([y for _,y in data],out),loss=loss/len(data))


def rec_rank(r):
    dev=r['internal']
    return (dev['accuracy'],dev['macro_f1'],-dev['loss'])


def step(model,head,opt,examples,cache_indices,ix,targets,type_data,mode,feature_weight,cfg):
    ids,mask,y=tensor_batch(examples,ix)
    opt.zero_grad(set_to_none=True)
    do_features=mode in ('feature','transfer')
    if do_features:
        output,h1,h2=model(ids,mask,features=True)
    else:
        output=model(ids,mask)
    ce=F.cross_entropy(output,y,label_smoothing=cfg['smoothing'])
    terms=[ce.detach().item(),0.,0.,0.]
    total=ce
    if mode!='ce':
        logits,z=targets.pick([cache_indices[i] for i in ix],ids.shape[1],do_features)
        kd=distill_loss(output,logits,cfg)
        k=cfg['logit_weight']
        total=kd if mode=='transfer' else (1-k)*ce+k*kd
        if mode=='transfer':
            terms[0]=0.
        terms[1]=kd.detach().item()
    if do_features:
        value=head(h1,h2,z,mask)
        # Vocab is shared with the teacher, but every vector is random at initialization.
        # Regress observed token types and a small uniform sample of types per update.
        types=torch.cat((ids[mask].unique(),torch.randint(104,cfg['arch']['vocab_size'],(256,))))
        lexical=(1-F.cosine_similarity(model.tokens(types),type_data[types].float(),dim=-1)).mean()
        total=total+feature_weight*(value+.36*lexical)
        terms[2:]=[value.detach().item(),lexical.detach().item()]
    total.backward()
    torch.nn.utils.clip_grad_norm_([*model.parameters(),*head.parameters()],1.)
    opt.step()
    return terms,0 if mode=='transfer' else int((output.detach().argmax(-1)==y).sum())


def schedule(epoch,phase,cfg):
    if phase=='root':
        return .15 if epoch<=2 else .08
    if epoch<=2:
        return 1.80
    return .62 if epoch<=4 else .27


def optimizer(model,head,mode,lr,cfg):
    params=list(model.parameters())+(list(head.parameters()) if mode in ('feature','transfer') else [])
    return torch.optim.AdamW(params, lr=lr,weight_decay=cfg['weight_decay'],fused=True)


def benchmark(exp,indices,targets,types,cfg):
    times={}
    for mode in ('ce','feature'):
        m,h=init(cfg,cfg['seed'])
        opt=optimizer(m,h,mode,cfg['learning_rate'],cfg)
        ix=batches(exp,cfg['batch'],581)
        for batch in ix[:4]:step(m,h,opt,exp,indices,batch,targets,types,mode,schedule(1,'expanded',cfg),cfg)
        start=time.monotonic()
        for batch in ix[4:40]:step(m,h,opt,exp,indices,batch,targets,types,mode,schedule(1,'expanded',cfg),cfg)
        elapsed=time.monotonic()-start
        times[mode]=dict(updates=36,seconds=elapsed,estimated_expanded_seconds=elapsed/36*len(ix))
        print('timing',mode,times[mode],flush=True)
    return times


def charge_alloc(cfg,probe,remaining,expanded,roots):
    feature=probe['feature']['estimated_expanded_seconds']
    ce=probe['ce']['estimated_expanded_seconds']
    # Roots tend to be longer than expanded phrases. Budget with a conservative root surcharge.
    root_ratio=len(roots)/len(expanded)*1.85
    usable=(remaining-cfg['reserve_seconds'])/1.18
    candidates=[]
    for e in range(cfg['preferred_expanded_epochs'],cfg['min_expanded_epochs']-1,-1):
        single=(2*ce+feature)*(e+cfg['root_epochs']*root_ratio)
        for rep in (True,False):
            total=single+(ce+feature)*(e+cfg['root_epochs']*root_ratio)*int(rep)
            if total<=usable:
                candidates.append((e,rep,total))
    if not candidates:
        # Still finish a matched, fixed-budget three-arm comparison; fewer epochs are a declared fallback.
        for e in range(cfg['min_expanded_epochs']-1,0,-1):
            projected=(2*ce+feature)*(e+2*root_ratio)
            if projected<=usable:
                return dict(expanded_epochs=e,root_epochs=2,replicate=False,projected_seconds=projected,
                            remaining_seconds=remaining, reduced=True)
        raise TimeoutError('Too little CPU budget for three matched arms')
    # Prioritize a paired replication with at least four full expanded epochs.
    e,rep,projected=max(candidates,key=lambda q:(q[1],q[0]))
    return dict(expanded_epochs=e,root_epochs=cfg['root_epochs'],replicate=rep,projected_seconds=projected,
                remaining_seconds=remaining,reduced=False)


def fit_phase(model,heads,mode,name,phase,epochs,data,indices,targets,types,val,a,cfg,seed,deadline,history,aux_weight=None,lineage=None):
    base_lr=cfg['learning_rate'] if phase=='expanded' else cfg['root_learning_rate']
    path=a.out/'runs'/name
    opt=optimizer(model,heads,mode,base_lr,cfg)
    sb=cfg['batch']
    updates=math.ceil(len(data)/sb)
    warm=max(1,round(updates*epochs*.07))
    best=None
    for ep in range(1,epochs+1):
        started=last=time.monotonic()
        model.train()
        heads.train()
        seed_all(seed*10000+ep+(1000 if phase=='root' else 0))
        plans=batches(data,sb,seed*10000+ep)
        correct=0
        raw=np.zeros(4)
        for j,ix in enumerate(plans):
            now=time.monotonic()
            if now>=deadline:
                raise TimeoutError('Training budget reserved for final freeze/evaluation')
            if now-last>=45:
                print(f'{name}/{phase} {ep}/{epochs} at {j}/{updates} updates; {now-started:.0f}s this epoch',flush=True)
                last=now
            n=(ep-1)*updates+j
            ratio=(n+1)/warm if n<warm else .19+.81*(1+math.cos(math.pi*(n-warm)/max(1,epochs*updates-warm-1)))/2
            opt.param_groups[0]['lr']=base_lr*ratio
            terms,hits=step(model,heads,opt,data,indices,ix,targets,types,mode,schedule(ep,phase,cfg) if aux_weight is None else aux_weight,cfg)
            raw+=np.asarray(terms)*len(ix)
            correct+=hits
        elapsed=time.monotonic()-started
        record=dict(phase=phase,epoch=ep,internal=evaluate(model,val,sb),updates=updates,training_seconds=elapsed,
                    seconds=time.monotonic()-started,train_accuracy=None if mode=='transfer' else correct/len(data),train_losses=dict(zip(
                    ('ce','kd','projected_context','projected_types'),(raw/len(data)).tolist())))
        history.append(record)
        if best is None or rec_rank(record)>rec_rank(best):
            best=record
            save(path/phase,model,a.teacher,dict(kind=KIND,max_len=cfg['max_length'],arch=cfg['arch'],
                 representation_study=dict(version=1,arm=mode,seed=seed,phase=phase,epoch=ep,init='random',
                 tokenizer_sha256=ASSETS['vocab.txt'],continued_from=lineage)))
            if mode in ('feature','transfer'):
                save_file({k:v.detach().contiguous() for k,v in heads.state_dict().items()},str(path/(phase+'-feature-head.tmp')))
                (path/(phase+'-feature-head.tmp')).replace(path/(phase+'-feature-head.safetensors'))
        put_json(path/'history.json',history)
        print(f'{name}/{phase} {ep}/{epochs}: {record["internal"]["accuracy"]:.4%} internal; {elapsed:.1f}s',flush=True)
        if phase=='expanded' and ep==cfg['pilot_expanded_epochs']:
            print(f'{name}: prespecified pilot milestone; continue fixed schedule, no SST dev evaluation',flush=True)
    return dict(best,bundle=(path/phase).relative_to(a.out).as_posix())


def training(a,cfg):
    begin=time.monotonic()
    if (a.out/'study-lock.json').exists():
        raise ValueError('Training already attempted in this study')
    feature_meta=get_json(a.out/'features.json')
    cache_dir=a.out/'training-features'
    cache_manifest=cache_dir/'manifest.json'
    cumulative=feature_meta['elapsed_seconds']
    deadline=begin+cfg['budget_seconds']-cumulative-90
    if sha256(cache_manifest)!=feature_meta['manifest_sha256']:
        raise ValueError('Teacher feature manifest integrity failure')
    if get_json(a.out/'feature-lock.json')['config_sha256']!=sha256(a.config):
        raise ValueError('Teacher feature config changed')
    tok=read_tokenizer(a.teacher)
    ex,roots,val,dev,rows,_=inputs(a.data,cfg)
    seq=teacher_tokens(tok,rows,cfg['max_length'])
    binding=bind(rows,seq,feature_meta['tokenization'],cfg)
    arrays=shards(cache_dir,binding,seq,cfg)
    types=binary_read(a.out/'type-features.npy',feature_meta['type_sha256'],
                      (cfg['arch']['vocab_size'],cfg['arch']['width']),np.float16)
    types=torch.from_numpy(types.copy())
    targets=Targets(arrays,cfg['shard_rows'],cfg['feature_width'])
    ids={r.id:i for i,r in enumerate(rows)}
    exp_i,root_i=([ids[r.id] for r in v] for v in (ex,roots))
    ex_d,root_d=([(seq[ids[r.id]],r.label) for r in v] for v in (ex,roots))
    val_d=list(zip(teacher_tokens(tok,val,cfg['max_length']),[r.label for r in val]))
    probe=benchmark(ex_d,exp_i,targets,types,cfg)
    plan=charge_alloc(cfg,probe,deadline-time.monotonic()+90,ex,roots)
    lock=dict(locked_at_utc=utc(),inputs=lock_inputs(a.config,a.aux_config),allocation=plan,probe=probe,
              feature_manifest_sha256=sha256(cache_manifest),selection='internal accuracy, macro-F1, then lower CE; earlier epoch ties')
    put_json(a.out/'study-lock.json',lock)
    print('study-lock',json.dumps(lock),flush=True)
    attempts=[]
    launch=time.monotonic()

    def run(mode,seed):
        name=f'{mode}-s{seed}'
        rec=dict(arm=mode,seed=seed,name=name,status='running')
        attempts.append(rec)
        put_json(a.out/'attempts.json',attempts)
        t0=time.monotonic()
        history=[]
        try:
            model,heads=init(cfg,seed)
            rec['parameters']=sum(p.numel() for p in model.parameters())
            common=dict(heads=heads,mode=mode,name=name,targets=targets,types=types,val=val_d,a=a,cfg=cfg,
                        seed=seed,deadline=deadline,history=history)
            pre=fit_phase(model,phase='expanded',epochs=plan['expanded_epochs'],data=ex_d,indices=exp_i,**common)
            model,_,_=load_bundle(a.out/pre['bundle'])
            if mode=='feature':
                from safetensors.torch import load_file
                heads.load_state_dict(load_file(str(a.out/'runs'/name/'expanded-feature-head.safetensors'),device='cpu'))
            post=fit_phase(model,phase='root',epochs=plan['root_epochs'],data=root_d,indices=root_i,**common)
            best=max((pre,post),key=rec_rank)
            rec.update(best,status='complete',updates=sum(r['updates'] for r in history),
                       training_seconds=sum(r['training_seconds'] for r in history))
        except Exception as e:
            rec.update(status='failed',error=f'{type(e).__name__}: {e}')
            raise
        finally:
            rec['wall_seconds']=time.monotonic()-t0
            put_json(a.out/'attempts.json',attempts)
        return rec

    seed=cfg['seed']
    # Run all controls without consulting SST dev. Fixed schedules are computed from throughput only.
    f=run('feature',seed)
    c=run('ce',seed)
    l=run('logit',seed)
    if plan['replicate']:
        try:
            f2=run('feature',cfg['replicate_seed'])
            c2=run('ce',cfg['replicate_seed'])
        except TimeoutError as e:
            print('budget stop in optional paired replication',e,flush=True)
    # The primary comparison always uses the paired original seed. Report any replications separately.
    primary={'feature':f,'ce':c,'logit':l}
    aux_cfg=get_json(a.aux_config)
    remain=deadline-time.monotonic()
    projected_aux=300+probe['feature']['estimated_expanded_seconds']*(
        2*aux_cfg['transfer_epochs']*aux_cfg['max_snippets']/len(ex)+
        4*len(roots)/len(ex)*1.85)*1.20
    eligible=(f['internal']['accuracy']<aux_cfg['enabled_if_internal_below'] and
              remain>=max(aux_cfg['minimum_remaining_seconds'],projected_aux))
    aux_decision=dict(eligible=eligible,remaining_seconds=remain,projected_seconds=projected_aux,
                      feature_internal=f['internal']['accuracy'],rule=aux_cfg)
    put_json(a.out/'aux-decision.json',aux_decision)
    print('auxiliary decision',json.dumps(aux_decision),flush=True)
    if eligible:
        try:
            ext,aux_targets=make_aux(a,cfg,aux_cfg,{key(r.text) for r in rows+val+dev},deadline-300)
            sample=sorted(range(len(ex)),key=lambda i:digest(['repr-replay',ex[i].id]))[:len(ext)]
            replay=[ex_d[i] for i in sample]
            replay_idx=[exp_i[i] for i in sample]
            from safetensors.torch import load_file
            chosen=[]
            for name,edata,indexed,teacher_data in [('sst-replay-s17',replay,replay_idx,targets),
                      ('imdb-transfer-s17',ext,list(range(len(ext))),aux_targets)]:
                record=dict(name=name,arm=name.rsplit('-s',1)[0],seed=seed,status='running',
                            parameters=f['parameters'],continued_from=f['bundle'])
                attempts.append(record)
                put_json(a.out/'attempts.json',attempts)
                start=time.monotonic()
                history=[]
                try:
                    m,_,_=load_bundle(a.out/f['bundle'])
                    _,h=init(cfg,seed)
                    h.load_state_dict(load_file(str(a.out/'runs'/f['name']/(f['phase']+'-feature-head.safetensors'))))
                    common=dict(heads=h,name=name,types=types,val=val_d,a=a,cfg=cfg,seed=seed,
                                deadline=deadline,history=history,lineage=f['bundle'])
                    transfer=fit_phase(m,mode='transfer',phase='transfer',epochs=aux_cfg['transfer_epochs'],data=edata,
                              indices=indexed,targets=teacher_data,aux_weight=aux_cfg['feature_weight'],**common)
                    m,_,_=load_bundle(a.out/transfer['bundle'])
                    h.load_state_dict(load_file(str(a.out/'runs'/name/'transfer-feature-head.safetensors')))
                    root=fit_phase(m,mode='feature',phase='root',epochs=aux_cfg['root_epochs'],data=root_d,
                                   indices=root_i,targets=targets,**common)
                    best=max((transfer,root),key=rec_rank)
                    record.update(best,status='complete',updates=sum(r['updates'] for r in history),
                                  training_seconds=sum(r['training_seconds'] for r in history))
                    chosen.append(record)
                except Exception as e:
                    record.update(status='failed',error=f'{type(e).__name__}: {e}')
                    raise
                finally:
                    record['wall_seconds']=time.monotonic()-start
                    put_json(a.out/'attempts.json',attempts)
            if chosen and rec_rank(max(chosen,key=rec_rank))>rec_rank(f):
                primary['continuation']=max(chosen,key=rec_rank)
        except (TimeoutError,ValueError,OSError) as e:
            aux_decision['failure']=f'{type(e).__name__}: {e}'
            put_json(a.out/'aux-decision.json',aux_decision)
            print('auxiliary attempt stopped',aux_decision['failure'],flush=True)
    dev_data=list(zip(teacher_tokens(tok,dev,cfg['max_length']),[r.label for r in dev]))
    finished=[r for r in attempts if r['status']=='complete']
    dev_results={}
    for r in finished:
        model,_,_=load_bundle(a.out/r['bundle'])
        replay=evaluate(model,val_d,cfg['batch'])
        if replay!=r['internal']:
            raise ValueError('Reloaded internal validation mismatch')
        dev_results[r['name']]=evaluate(model,dev_data,cfg['batch'])
    put_json(a.out/'dev.json',dev_results)
    elected={k:dict(record=v,bundle_sha256=hashes(a.out/v['bundle'])) for k,v in primary.items()}
    # Freeze hypotheses and comparisons before opening the known secondary test.
    freeze=dict(inputs=lock_inputs(a.config,a.aux_config),frozen_at_utc=utc(),primary=elected,
                elapsed_seconds=time.monotonic()-begin,student_update_seconds=sum(r['training_seconds'] for r in finished),
                student_runs_seconds=time.monotonic()-launch,rss_mib=rss_mb(),
                hashed_reports={n:sha256(a.out/n) for n in ('feature-lock.json','teacher-throughput.json','features.json',
                'study-lock.json','attempts.json','dev.json','aux-decision.json','aux-features.json') if (a.out/n).exists()})
    put_json(a.out/'freeze.json',freeze)
    print('freeze',sha256(a.out/'freeze.json'),flush=True)
    print('dev',json.dumps(dev_results),flush=True)


def secondary(a,cfg):
    begin=time.monotonic()
    path=a.out/'freeze.json'
    frozen=get_json(path)
    if frozen['inputs']!=lock_inputs(a.config,a.aux_config) or any(sha256(a.out/n)!=h for n,h in frozen['hashed_reports'].items()):
        raise ValueError('Frozen source or report mismatch')
    models={}
    for arm,r in frozen['primary'].items():
        path2=a.out/r['record']['bundle']
        if hashes(path2)!=r['bundle_sha256']:
            raise ValueError('Frozen bundle changed')
        models[arm]=load_bundle(path2)
    with (a.out/'secondary-opened.json').open('x') as f:
        json.dump(dict(freeze_sha256=sha256(path),opened_at_utc=utc()),f)
    fetch_files(a.data/'sst',SOURCE,{k:v for k,v in HASHES.items() if k.endswith('.test')})
    rows=load_split(a.data/'sst','test')
    y=[r.label for r in rows]
    pred={k:student_predict(model,list(zip(teacher_tokens(tok,rows,cfg['max_length']),y)),cfg['batch'])
          for k,(model,tok,_) in models.items()}
    result=dict(freeze_sha256=sha256(path),metrics={k:summary(y,p) for k,p in pred.items()},
                paired={f'{x}_minus_{z}':paired(y,pred[x],pred[z],cfg) for x,z in
                        ([('feature','ce'),('feature','logit'),('logit','ce')]+
                         ([('continuation','feature'),('continuation','ce')] if 'continuation' in models else []))},
                historical_original_train_test_duplicate_groups=2,known_test=True,elapsed_seconds=time.monotonic()-begin,
                rss_mib=rss_mb())
    put_json(a.out/'secondary.json',result)
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','secondary'))
    p.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--aux-config',type=Path,default=Path('configs/repr-auxiliary.json'))
    p.add_argument('--imdb',type=Path)
    for name in ('data','teacher','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    cfg=get_json(a.config)
    cpu(cfg['threads'])
    (training if a.action=='train' else secondary)(a,cfg)


if __name__=='__main__':
    main()

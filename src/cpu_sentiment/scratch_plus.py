"""Reproducible CPU-only supervised scratch study. Run via python -m cpu_sentiment.scratch_plus."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import torch
from torch.nn import functional as F

from .data import HASHES, SOURCE, fetch_files, load_split, sha256
from .model import ScratchPlusEncoder, batchize, fit_vocab, load_bundle, logits, save_bundle, tokenize, words
from .scratch_data import SHARD, merge, prepare, read_phrases
from .util import cpu, get_json, put_json, rss_mb, seed_all

KIND = 'scratch_plus_v1'


def metrics(cm):
    n = sum(map(sum, cm))
    correct = cm[0][0]+cm[1][1]
    acc = correct/n
    f1 = sum(2*cm[i][i]/max(1, sum(cm[i])+cm[0][i]+cm[1][i]) for i in (0,1))/2
    z = 1.95996398454
    mid = (acc+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n, correct=correct, accuracy=acc, macro_f1=f1, confusion_matrix=cm,
                wilson_95=[mid-half, mid+half])


def encode(rows, vocab, cap):
    seq = tokenize([r.text for r in rows], KIND, vocab, cap)
    return [(x, r.label) for x,r in zip(seq, rows)]


def batches(data, b, seed=None):
    ix = list(range(len(data)))
    if seed is None:
        return [ix[i:i+b] for i in range(0,len(ix),b)]
    rng = random.Random(seed)
    rng.shuffle(ix)
    result = []
    # Shuffle examples before sorting local pools; this limits padding without a length curriculum.
    for start in range(0, len(ix), b*32):
        pool = sorted(ix[start:start+b*32], key=lambda i: len(data[i][0]))
        result.extend(pool[j:j+b] for j in range(0,len(pool),b))
    rng.shuffle(result)
    return result


def tensor_batch(data, ix):
    x, y = zip(*(data[i] for i in ix))
    ids, mask = batchize(x)
    return ids, mask, torch.tensor(y)


@torch.inference_mode()
def assess(model, data, b):
    model.eval()
    cm = [[0,0],[0,0]]
    loss = 0.
    breakdown = {}
    for ix in batches(data,b):
        ids, mask, y = tensor_batch(data,ix)
        p = model(ids,mask)
        loss += F.cross_entropy(p,y,reduction='sum').item()
        pred = p.argmax(-1).tolist()
        for i,a,h in zip(ix,y.tolist(),pred):
            cm[a][h] += 1
            tokens = data[i][0]
            for key in (('length:<=12' if len(tokens)<=12 else 'length:13-24' if len(tokens)<=24 else 'length:25+'),
                        ('oov:yes' if 1 in tokens else 'oov:no')):
                item = breakdown.setdefault(key,{'n':0,'errors':0})
                item['n'] += 1
                item['errors'] += int(a!=h)
    return dict(metrics(cm), loss=loss/len(data), error_slices=breakdown)


def rank(row):
    return (row['dev']['accuracy'],row['dev']['macro_f1'])


def stats(rows, vocab, limit):
    toks = [words(r.text) for r in rows]
    lengths = sorted(map(len,toks))
    total = sum(lengths)
    return dict(n=len(toks), negative=sum(r.label==0 for r in rows), positive=sum(r.label==1 for r in rows),
                tokens=total, types=len({t for ts in toks for t in ts}), retained_vocab=len(vocab),
                p50=lengths[math.ceil(.5*len(toks))-1], p95=lengths[math.ceil(.95*len(toks))-1],
                p99=lengths[math.ceil(.99*len(toks))-1], max=lengths[-1],
                truncated_rows=sum(n>limit for n in lengths),
                lost_tokens=sum(max(0,n-limit) for n in lengths),
                oov_tokens=sum(t not in vocab for ts in toks for t in ts),
                oov_after_cap=sum(t not in vocab for ts in toks for t in ts[:limit]),
                retained_tokens=sum(min(n,limit) for n in lengths))


def fit_vocab_rows(rows, cfg):
    return fit_vocab((r.text for r in rows), cfg['vocab_cap'])


def run_phase(name, out, model, meta, vocab, train, dev, cfg, seed, deadline, epochs, lr,
              smoothing, patience, minimum, resume=False):
    out.mkdir(parents=True,exist_ok=True)
    report = out/'history.json'
    local = out/'resume.pt'
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg['optimizer']['weight_decay'])
    history = []
    if resume and local.is_file():
        state = torch.load(local,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
        put_json(report,history)
    best = max(history,key=rank) if history else None
    batch = cfg['batch']
    steps = math.ceil(len(train)/batch)
    warm = max(1,round(epochs*steps*cfg['optimizer']['warmup_fraction']))
    floor = cfg['optimizer']['min_lr_ratio']
    for ep in range(len(history)+1,epochs+1):
        if best and ep-1>=minimum and ep-1-best['epoch']>=patience:
            break
        start = time.monotonic()
        model.train()
        seed_all(seed*1000+ep)
        cm = [[0,0],[0,0]]
        loss_sum = 0.
        probe_start = start
        probe_rows = 0
        for i, ix in enumerate(batches(train,batch,seed*1000+ep)):
            if time.monotonic()>=deadline:
                raise TimeoutError('CPU study budget reached; completed epochs are checkpointed')
            step = (ep-1)*steps+i
            ratio = ((step+1)/warm if step<warm else floor+(1-floor)*.5*(1+math.cos(
                math.pi*(step-warm)/max(1,epochs*steps-warm-1))))
            opt.param_groups[0]['lr'] = lr*ratio
            ids,mask,y = tensor_batch(train,ix)
            opt.zero_grad(set_to_none=True)
            p = model(ids,mask)
            loss = F.cross_entropy(p,y,label_smoothing=smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            loss_sum += loss.item()*len(ix)
            for a,h in zip(y.tolist(),p.detach().argmax(-1).tolist()):
                cm[a][h] += 1
            if ep == 1 and i < 24:
                probe_rows += len(ix)
                if i == 23:
                    elapsed = time.monotonic()-probe_start
                    put_json(out/'throughput.json',dict(steps=24, examples=probe_rows, seconds=elapsed,
                             examples_per_second=probe_rows/elapsed, projected_epoch_seconds=elapsed*len(train)/probe_rows))
                    print(name, '24-step throughput', round(probe_rows/elapsed,1), 'examples/s',flush=True)
                    if time.monotonic()+elapsed*len(train)/probe_rows > deadline:
                        raise TimeoutError('Throughput probe projects insufficient time for a full epoch')
        train_s = time.monotonic()-start
        row = dict(epoch=ep,train=dict(metrics(cm),loss=loss_sum/len(train)),dev=assess(model,dev,batch),
                   training_seconds=train_s,wall_seconds=time.monotonic()-start, final_lr=lr*ratio)
        history.append(row)
        if best is None or rank(row)>rank(best):
            best = row
            save_bundle(out/'best',model,vocab,dict(meta,phase=name,epoch=ep,seed=seed))
        tmp = local.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history),tmp)
        os.replace(tmp,local)
        put_json(report,history)
        print(f"{out.parent.name}/{name} e{ep}: train {row['train']['accuracy']:.4f}, dev {row['dev']['accuracy']:.4f}, F1 {row['dev']['macro_f1']:.4f}, {train_s:.1f}s",flush=True)
    return dict(best, bundle=str(out/'best'), phase=name)


def candidate(mode, seed, records, cfg, out, deadline, resume):
    roots,expanded,dev = records
    home = out/f'{mode}-s{seed}'
    vocab = fit_vocab_rows(roots if mode=='roots' else expanded,cfg)
    cap = cfg['max_len']
    meta = dict(kind=KIND,max_len=cap,arch=dict(cfg['arch'],max_len=cap,vocab_size=len(vocab)+2),recipe=mode)
    seed_all(seed)
    model = ScratchPlusEncoder(**meta['arch'])
    params = sum(p.numel() for p in model.parameters())
    if not (home/'data-stats.json').exists():
        put_json(home/'data-stats.json',dict(root=stats(roots,vocab,cap),dev=stats(dev,vocab,cap),
            fit=stats(roots if mode=='roots' else expanded,vocab,cap),parameters=params,arch=meta['arch']))
    root_d, dev_d = encode(roots,vocab,cap), encode(dev,vocab,cap)
    opt = cfg['optimizer']
    base = (model,meta,vocab)
    if mode=='roots':
        best = run_phase('roots',home/'roots',*base,root_d,dev_d,cfg,seed,deadline,cfg['sentence_epochs'],
                         opt['lr'],opt['label_smoothing'],cfg['patience'],4,resume)
    else:
        pre = run_phase('expanded',home/'expanded',*base,encode(expanded,vocab,cap),dev_d,cfg,seed,deadline,
                        cfg['expanded_epochs'],opt['lr'],opt['label_smoothing'],2,cfg['expand_first_stop_epoch'],resume)
        model,_,_ = load_bundle(Path(pre['bundle']))
        fallback = mode=='expanded-sharp'
        con = run_phase('consolidate',home/'consolidate',model,meta,vocab,root_d,dev_d,cfg,seed,deadline,
                        cfg['consolidation_epochs'],cfg['fallback_consolidation_lr'] if fallback else cfg['consolidation_lr'],
                        cfg['fallback_smoothing'] if fallback else opt['label_smoothing'],cfg['patience'],2,resume)
        best = max([pre,con],key=rank)
    return dict(best,recipe=mode,seed=seed,parameters=params)


def hashes(folder):
    return {p.name:sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}


def study(a,cfg):
    deadline = time.monotonic()+cfg['budget_seconds']
    a.out.mkdir(parents=True,exist_ok=True)
    config_hash=sha256(a.config)
    sources={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py') if p.name in
             ('scratch_plus.py','scratch_data.py','model.py','data.py','util.py')}
    lock=dict(config_sha256=config_hash,source_sha256=sources)
    if (a.out/'study-lock.json').exists():
        if not a.resume or get_json(a.out/'study-lock.json')!=lock or (a.out/'freeze.json').exists():
            raise ValueError('Study exists, is frozen, or differs from the resume configuration')
    else:
        put_json(a.out/'study-lock.json',lock)
    original = load_split(a.data/'sst','train')
    dev = load_split(a.data/'sst','dev')
    roots,expanded,audit = merge(original,read_phrases(a.data/SHARD),(r.text for r in dev))
    orig_t = fit_vocab((r.text for r in original),8000)
    audit['original_8000_48']={s:stats(rows,orig_t,48) for s,rows in [('train',original),('dev',dev)]}
    put_json(a.out/'data-audit.json',audit)
    records = (roots,expanded,dev)
    done = []
    progress = a.out/'candidates.json'
    def do(mode,seed):
        rec = candidate(mode,seed,records,cfg,a.out,deadline,a.resume)
        done.append(rec)
        put_json(progress,done)
        return rec
    s0,s1,s2 = cfg['seed_order']
    try:
        pilot = [do('roots',s0),do('expanded',s0)]
        if max(x['dev']['accuracy'] for x in pilot)<.80:
            # The alternate branch shares the exact same deterministic expanded phase.
            from shutil import copytree
            dest = a.out/f'expanded-sharp-s{s0}'/'expanded'
            copytree(a.out/f'expanded-s{s0}'/'expanded',dest,dirs_exist_ok=True)
            a.resume = True
            pilot.append(do('expanded-sharp',s0))
        winner = max(pilot,key=rank)
        replicas = [winner,do(winner['recipe'],s1),do(winner['recipe'],s2)]
    except TimeoutError as e:
        put_json(a.out/'budget-stop.json',dict(reason=str(e),completed=[(r['recipe'],r['seed']) for r in done]))
        print(str(e),flush=True)
        return
    selected = sorted(replicas,key=lambda r:(*rank(r),r['seed']))[1]
    freeze = dict(lock,selection=selected,bundle_sha256=hashes(Path(selected['bundle'])),
             candidates_sha256=sha256(progress),data_audit_sha256=sha256(a.out/'data-audit.json'),
             replicates=replicas, mean_dev_accuracy=statistics.mean(r['dev']['accuracy'] for r in replicas),
             sd_dev_accuracy=statistics.stdev(r['dev']['accuracy'] for r in replicas),
             mean_dev_macro_f1=statistics.mean(r['dev']['macro_f1'] for r in replicas),
             sd_dev_macro_f1=statistics.stdev(r['dev']['macro_f1'] for r in replicas),
             peak_rss_mib=rss_mb(), elapsed_seconds=cfg['budget_seconds']-(deadline-time.monotonic()))
    put_json(a.out/'freeze.json',freeze)
    print('Freeze',sha256(a.out/'freeze.json'), 'selected',selected['recipe'],selected['seed'],selected['dev']['accuracy'],flush=True)


def secondary(a,cfg):
    freeze = get_json(a.out/'freeze.json')
    select = freeze['selection']
    bundle=Path(select['bundle'])
    if (hashes(bundle)!=freeze['bundle_sha256'] or sha256(a.config)!=freeze['config_sha256']
        or sha256(a.out/'candidates.json')!=freeze['candidates_sha256']
        or sha256(a.out/'data-audit.json')!=freeze['data_audit_sha256']
        or any(sha256(Path(__file__).parent/n)!=h for n,h in freeze['source_sha256'].items())):
        raise ValueError('Frozen source, bundle, data audit, candidates or config mismatch')
    model,vocab,meta=load_bundle(bundle)
    marker = a.out/'secondary-opened.json'
    with marker.open('x') as f:
        json.dump(dict(freeze_sha256=sha256(a.out/'freeze.json'),event='authorized secondary test opening'),f)
    fetch_files(a.data/'sst', SOURCE, {k:v for k,v in HASHES.items() if k.endswith('.test')})
    test=load_split(a.data/'sst','test')
    result=assess(model,encode(test,vocab,meta['max_len']),cfg['batch'])
    ids,mask=batchize(tokenize(['The performances make this worth watching despite its uneven ending.'],KIND,vocab,meta['max_len']))
    ms=[]
    with torch.inference_mode():
        for i in range(120):
            start=time.perf_counter_ns()
            logits(model,KIND,ids,mask)
            if i>=20: ms.append((time.perf_counter_ns()-start)/1e6)
    put_json(a.out/'secondary.json',dict(label='Secondary evaluation on previously used benchmark',
         freeze_sha256=sha256(a.out/'freeze.json'),metrics=result,
         cpu_latency=dict(median_ms=statistics.median(ms),p95_ms=sorted(ms)[94],tokens=ids.shape[1],
                          scope='single-item, warm, forward only, excludes tokenization',threads=cfg['threads']),
         existing_train_test_duplicate_groups=2))
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','study','secondary'))
    p.add_argument('--config',type=Path,default=Path('configs/scratch-plus.json'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cfg=get_json(a.config)
    cpu(cfg['threads'])
    if a.action=='prepare': prepare(a.data)
    elif a.action=='study': study(a,cfg)
    else: secondary(a,cfg)


if __name__=='__main__':
    main()

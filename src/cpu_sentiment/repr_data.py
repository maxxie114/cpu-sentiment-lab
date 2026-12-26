"""Train-only deterministic splits and memory-mapped projected teacher features."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .data import load_split, sha256
from .kd_cache import ASSETS, REVISION, TEACHER, digest, load_teacher, teacher_tokens, token_spec
from .scratch_data import SHARD, key, merge, read_phrases
from .util import cpu, get_json, put_json, rss_mb


def inputs(data, cfg):
    train = load_split(data/'sst', 'train')
    dev = load_split(data/'sst', 'dev')
    roots, expanded, audit = merge(train, read_phrases(data/SHARD), (r.text for r in dev))
    internal = []
    for label in (0,1):
        ordered = sorted((r for r in roots if r.label == label), key=lambda r:digest([cfg['internal_salt'],r.id]))
        internal.extend(ordered[:cfg['internal_per_label']])
    hold = {key(r.text) for r in internal}
    roots = [r for r in roots if key(r.text) not in hold]
    # Include train-only roots excluded from expansion due to conflicting phrase labels;
    # never use the conflicting merged phrase group as supervised expanded data.
    expanded = [r for r in expanded if key(r.text) not in hold]
    byid = {r.id:i for i,r in enumerate(expanded)}
    cache_rows = expanded+[r for r in roots if r.id not in byid]
    return expanded, roots, internal, dev, cache_rows, audit


def project_matrix(rows, cols, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    if cols > rows:
        raise ValueError('Projection cannot increase dimension')
    q, r = torch.linalg.qr(torch.randn(rows, cols, generator=g), mode='reduced')
    return q*torch.where(torch.diag(r)<0,-1,1)


def binary_read(path, digest_value, shape, dtype):
    if sha256(path) != digest_value:
        raise ValueError(f'Feature hash mismatch: {path.name}')
    values = np.load(path, encoding='ASCII', allow_pickle=False, mmap_mode='r')
    if values.dtype != dtype or values.shape != shape:
        raise ValueError(f'Feature layout mismatch: {path.name}')
    return values


def dump_array(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f, value, allow_pickle=False)
    tmp.replace(path)
    return sha256(path)


def bind(rows, seq, spec, cfg):
    from .kd_cache import identity
    b = identity(rows, spec)
    b.update(tokens_sha256=digest(seq), projection_seed=cfg['projection_seed'],
             rank=cfg['feature_width'], teacher_layers=[3,6], layout='ragged:tokens,layer,channel-fp16:v1')
    return b


@torch.inference_mode()
def score(model, tok, seq, projection, batch, deadline):
    lengths = np.asarray([len(x) for x in seq],dtype=np.int64)
    off = np.r_[0,np.cumsum(lengths)]
    feat = np.empty((off[-1],2,projection.shape[1]),dtype=np.float16)
    logits = np.empty((len(seq),2),dtype=np.float32)
    order = sorted(range(len(seq)),key=lambda i:len(seq[i]))
    for j in range(0,len(seq),batch):
        if time.monotonic() > deadline:
            raise TimeoutError('Teacher feature budget reached')
        ix = order[j:j+batch]
        vals = tok.pad({'input_ids':[seq[i] for i in ix]}, return_tensors='pt')
        y = model(**vals, output_hidden_states=True)
        target = torch.stack([y.hidden_states[l] @ projection for l in (3,6)],dim=2).to(torch.float16).numpy()
        pred = y.logits.numpy()
        if not np.isfinite(target).all() or not np.isfinite(pred).all():
            raise ValueError('Non-finite teacher targets')
        for k,i in enumerate(ix):
            feat[off[i]:off[i+1]] = target[k,:lengths[i]]
            logits[i] = pred[k]
    return feat,logits


def shards(folder, binding, seq, cfg, scorer=None):
    """On reuse, validate full identity, per-shard index, content and shape."""
    path = folder/'manifest.json'
    n, width, step = len(seq), cfg['feature_width'], cfg['shard_rows']
    if not n or binding['tokens_sha256'] != digest(seq) or len(binding['rows']) != n:
        raise ValueError('Invalid feature sequence binding')
    if path.exists():
        store = get_json(path)
        if (store['binding'] != binding or store['step'] != step):
            raise ValueError('Feature identity mismatch')
    elif scorer is not None:
        store = dict(binding=binding, step=step, shards=[])
        folder.mkdir(parents=True,exist_ok=True)
    else:
        raise ValueError('No teacher feature cache')
    starts = list(range(0,n,step))
    if len(store['shards'])>len(starts):
        raise ValueError('Extra feature shards')
    arrays=[]
    for j,start in enumerate(starts):
        end = min(start+step,n)
        offsets = np.r_[0,np.cumsum([len(s) for s in seq[start:end]])]
        names=[f'{j:04d}-feat.npy',f'{j:04d}-logits.npy']
        header=dict(start=start,end=end,n_tokens=int(offsets[-1]), files=names,
                    identity_sha256=digest(binding['rows'][start:end]))
        if j < len(store['shards']):
            r=store['shards'][j]
            if any(r.get(k)!=v for k,v in header.items()):
                raise ValueError('Feature shard alignment mismatch')
        elif scorer:
            t0=time.monotonic()
            values=scorer(seq[start:end])
            h=[dump_array(folder/name,v) for name,v in zip(names,values)]
            r=dict(header,sha256=h,seconds=time.monotonic()-t0)
            store['shards'].append(r)
            put_json(path,store)
            print(f'feature-cache {end}/{n} rows, shard {r["seconds"]:.1f}s',flush=True)
        else:
            raise ValueError('Incomplete feature cache')
        arrays.append((offsets,binary_read(folder/names[0],r['sha256'][0],(offsets[-1],2,width),np.float16),
                       binary_read(folder/names[1],r['sha256'][1],(end-start,2),np.float32)))
    return arrays


class Targets:
    def __init__(self, arrays, step, width):
        self.arrays,self.step,self.width=arrays,step,width

    def pick(self, indices, length, include_features):
        batch=np.zeros((len(indices),length,2,self.width),dtype=np.float32) if include_features else None
        logits=np.empty((len(indices),2),dtype=np.float32)
        for j,i in enumerate(indices):
            shard, rel=divmod(i,self.step)
            off,features,pred = self.arrays[shard]
            logits[j]=pred[rel]
            if include_features:
                a,b=off[rel:rel+2]
                if b-a>length:
                    raise ValueError('Unaligned feature length')
                batch[j,:b-a]=features[a:b]
        return torch.from_numpy(logits), torch.from_numpy(batch) if include_features else None


@torch.inference_mode()
def type_targets(model, width):
    mat=model.distilbert.embeddings.word_embeddings.weight.detach().float()
    centered=mat-mat.mean(0)
    _, vectors=torch.linalg.eigh(centered.T@centered)
    return (centered@vectors[:,-width:]).half().numpy()


def cache_study(data, teacher, out, config):
    begin=time.monotonic()
    cfg=get_json(config)
    deadline=begin+min(cfg['budget_seconds']*.2,1250)
    out.mkdir(parents=True,exist_ok=True)
    src=Path(__file__)
    runlock = dict(config_sha256=sha256(config),source_sha256=sha256(src),base=cfg['code_base'])
    lock=out/'feature-lock.json'
    if lock.exists():
        # Charge the full previous cache budget if interrupted by a crash; no untracked retry.
        raise ValueError('Existing invocation: preserve evidence; use a fresh output for an independently budgeted run')
    put_json(lock,runlock)
    expanded, roots, internal, dev, rows, audit=inputs(data,cfg)
    model,tok=load_teacher(teacher)
    spec=token_spec(tok,cfg['max_length'])
    seq=teacher_tokens(tok,rows,cfg['max_length'])
    projection=project_matrix(model.config.dim,cfg['feature_width'],cfg['projection_seed'])
    ranked=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    sample=[seq[ranked[(2*i+1)*len(seq)//512]] for i in range(256)]
    start=time.monotonic()
    score(model,tok,sample,projection,cfg['teacher_batch'],deadline)
    elapsed=time.monotonic()-start
    probe=dict(rows=256,seconds=elapsed,projected_seconds=elapsed*len(rows)/256)
    put_json(out/'teacher-throughput.json',probe)
    print('teacher throughput', json.dumps(probe),flush=True)
    binding=bind(rows,seq,spec,cfg)
    folder=out/'training-features'
    arrays=shards(folder,binding,seq,cfg,lambda s:score(model,tok,s,projection,cfg['teacher_batch'],deadline))
    embed_hash=dump_array(out/'type-features.npy',type_targets(model,cfg['arch']['width']))
    f=get_json(folder/'manifest.json')
    put_json(out/'features.json',dict(elapsed_seconds=time.monotonic()-begin, teacher_shard_seconds=sum(s['seconds'] for s in f['shards']),
          rss_mib=rss_mb(),expanded_rows=len(expanded),root_rows=len(roots),internal_rows=len(internal),dev_rows=len(dev),
          cache_rows=len(rows),added_root_only_rows=len(rows)-len(expanded),tokenization=spec, teacher=TEACHER,revision=REVISION,
          teacher_assets=ASSETS,manifest_sha256=sha256(folder/'manifest.json'),type_sha256=embed_hash,
          projection_sha256=digest(projection.tolist()),split_ids_sha256={k:digest([r.id for r in v]) for k,v in
          [('expanded',expanded),('roots',roots),('internal',internal)]}, audit_before_internal=audit,
          shard_records=f['shards'], target_bytes=sum(p.stat().st_size for p in folder.glob('*.npy'))))
    print('feature/cache complete',len(rows),'training rows,',round(time.monotonic()-begin,1),'seconds',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','teacher','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    a=p.parse_args()
    cpu(get_json(a.config)['threads'])
    cache_study(a.data,a.teacher,a.out,a.config)


if __name__=='__main__':
    main()

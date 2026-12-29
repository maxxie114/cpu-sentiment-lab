"""Bounded, matched joint adaptation with validation-only endpoint nomination."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import BertTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/full_review_distillation_v2'))
from model import ARCH, ReviewTransformer, pack
from train import Corpus, batches_for_eval, evaluate
from evaluate import TestCorpus
from cpu_sentiment.data import load_split, HASHES
from cpu_sentiment.scratch_data import merge, read_phrases, key, SHARD
from cpu_sentiment.research_imdb import cleaned

PARENT_SHA = '508c85d4035f8c98458638aa6e73f91bf9e9e20d8efce30582c60951b0aa73a6'
IMDB_SHA = 'b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    temp.replace(p)


def read(p):
    return json.loads(p.read_text())


def dpo_loss(z, reference, labels, beta):
    return F.softplus(-beta * (2 * labels - 1) * (z - reference))


class Sequences:
    def __init__(self, seq, labels):
        self.seq = seq
        self.y = np.asarray(labels, dtype=np.float32)
        self.chunks = np.asarray([max(1, (len(x)+125)//126) for x in seq])

    def sequence(self, i):
        return self.seq[i]


def model_from(path, device):
    m = ReviewTransformer(**ARCH).to(device)
    m.load_state_dict(load_file(str(path)), strict=True)
    return m


def stats(y, logits):
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)
    assert logits.shape == y.shape and np.isfinite(logits).all()
    return dict(n=len(y), correct=int(((logits > 0) == y).sum()),
                accuracy=float(((logits > 0) == y).mean()),
                loss=float(np.mean(np.logaddexp(0, logits)-y*logits)))


def validation(m, datasets, device, budget, out, prefix):
    scores = {}
    for name, c in datasets.items():
        metrics, z = evaluate(m, c, range(len(c.y)), device, budget)
        np.savez_compressed(out / f'{prefix}-{name}.npz', logits=z, labels=c.y)
        scores[name] = metrics
    scores['mean_accuracy'] = float(np.mean([scores[k]['accuracy'] for k in datasets]))
    scores['minimum_accuracy'] = min(scores[k]['accuracy'] for k in datasets)
    scores['mean_loss'] = float(np.mean([scores[k]['loss'] for k in datasets]))
    return scores


class CyclingPools:
    def __init__(self, groups, seed):
        self.rng = np.random.default_rng(seed)
        self.groups = groups
        self.remaining = {k: [] for k in groups}

    def take(self, name, n):
        answer = []
        while len(answer) < n:
            if not self.remaining[name]:
                self.remaining[name] = self.rng.permutation(self.groups[name]).tolist()
            candidate = self.remaining[name].pop()
            if candidate in answer:
                self.remaining[name].insert(0, candidate)
            else:
                answer.append(candidate)
        return answer


def prepare(a, cfg):
    w = a.archive / 'full-review-distillation-v2'
    old = Corpus(w / 'dataset')
    parent = w / 'runs/distilled/epoch-6.safetensors'
    assert sha(parent) == PARENT_SHA
    sstdata = a.archive / 'final-evaluation-2026-12-27/data'
    ssttest = a.archive / 'full-review-sst-transfer-v1/sst'
    assert sha(ssttest / 'stsa.binary.test') == HASHES['stsa.binary.test']
    assert sha(a.imdb_test) == IMDB_SHA
    # Contamination screening reads only test text, not numeric labels.
    testtext = [line.split(maxsplit=1)[1] for line in (ssttest/'stsa.binary.test').read_text().splitlines()]
    sstdev = load_split(sstdata / 'sst', 'dev')
    ssttrain = load_split(sstdata / 'sst', 'train')
    original = pq.read_table(w/'data/train-00000-of-00001.parquet', columns=['text'])['text'].to_pylist()
    dev_ids = read(w/'dataset/private-gold-indices.json')['dev']
    imdbdevtext = [original[i] for i in dev_ids]
    imdbtesttext = pq.read_table(a.imdb_test, columns=['text'])['text'].to_pylist()
    exclusions = testtext + [r.text for r in sstdev] + imdbdevtext + imdbtesttext
    roots, expanded, audit = merge(ssttrain, read_phrases(sstdata / SHARD), exclusions)
    kept_keys = {key(r.text) for r in expanded}
    roots = [r for r in roots if key(r.text) in kept_keys]
    root_keys = {key(r.text) for r in roots}
    phrases = [r for r in expanded if key(r.text) not in root_keys]
    assert roots and phrases
    vocab = w / 'dataset/vocab.txt'
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True, model_max_length=1000000)
    rows = roots + phrases
    sseq = [x or [100] for x in tok([cleaned(r.text) for r in rows], add_special_tokens=False, truncation=False)['input_ids']]
    seq = sseq
    labels = [r.label for r in rows]
    targets = list(labels)
    groups = {'sst_roots': list(range(len(roots))), 'sst_phrases': list(range(len(roots), len(rows)))}
    excluded_hashes = {hashlib.sha256(cleaned(t).encode()).hexdigest() for t in testtext + [r.text for r in sstdev]}
    old_keys = read(w/'dataset/private-text-keys.json')
    removals = {}
    for name, bounds in [('imdb_gold', old.info['split']['gold']), ('imdb_pseudo', [old.info['gold_fit'], old.info['gold_fit']+cfg['imdb_pseudo_limit']])]:
        indices = [i for i in range(*bounds) if old_keys[i] not in excluded_hashes]
        removals[name] = bounds[1]-bounds[0]-len(indices)
        groups[name] = list(range(len(seq), len(seq)+len(indices)))
        seq.extend(old.sequence(i) for i in indices)
        labels.extend(float(old.y[i]) for i in indices)
        targets.extend(float(old.target[i]) for i in indices)
    corpus = Sequences(seq, labels)
    sdevseq = [x or [100] for x in tok([cleaned(r.text) for r in sstdev], add_special_tokens=False, truncation=False)['input_ids']]
    dev_indices = list(range(*old.info['split']['dev']))
    dev = {'sst': Sequences(sdevseq, [r.label for r in sstdev]),
           'imdb': Sequences([old.sequence(i) for i in dev_indices], old.y[dev_indices])}
    # Persist numeric training data for independent reproduction without raw texts.
    flat = array('i')
    offsets = [0]
    for s in seq:
        flat.extend(map(int, s)); offsets.append(len(flat))
    np.save(a.out/'train-tokens.npy', np.asarray(flat, dtype=np.int32))
    np.save(a.out/'train-offsets.npy', np.asarray(offsets, dtype=np.int64))
    np.save(a.out/'train-labels.npy', corpus.y)
    targets = np.asarray(targets, dtype=np.float32)
    np.save(a.out/'train-targets.npy', targets)
    plan = []
    sampler = CyclingPools(groups, cfg['seed'])
    for _ in range(cfg['epochs']*cfg['updates_per_epoch']):
        plan.append({name: sampler.take(name, n) for name, n in cfg['batch_counts'].items()})
    save(a.out/'private-plan.json', plan)
    data_audit = dict(group_counts={k: len(v) for k,v in groups.items()},
                      sst_merge=audit, imdb_replay_exclusions=removals,
                      dev_counts={k: len(v.y) for k,v in dev.items()},
                      test_labels_used_for_training=False, parent_historical_exposure_not_erased=True)
    save(a.out/'data-audit.json', data_audit)
    freeze = dict(config=cfg, parent_sha256=PARENT_SHA, arch=ARCH,
                  sources={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), SOURCE/'config.json', SOURCE/'PROTOCOL.md', ROOT/'experiments/full_review_distillation_v2/model.py', ROOT/'experiments/full_review_distillation_v2/train.py', ROOT/'src/cpu_sentiment/scratch_data.py']},
                  data_files={p.name: sha(p) for p in a.out.glob('train-*.npy')},
                  plan_sha256=sha(a.out/'private-plan.json'), data_audit_sha256=sha(a.out/'data-audit.json'),
                  old_dataset_sha256=sha(w/'dataset/ready.json'), vocab_sha256=sha(vocab),
                  created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    save(a.out/'freeze.json', freeze)
    return corpus, targets, dev, parent, vocab, plan


def train(a, cfg, corpus, targets, dev, parent, plan, start):
    device = a.device
    preds = a.out/'validation-predictions'; preds.mkdir()
    m = model_from(parent, device)
    baseline = validation(m, dev, device, cfg['chunk_budget'], preds, 'parent')
    print('BASELINE', json.dumps(baseline), flush=True)
    save(a.out/'baseline-validation.json', baseline)
    m.eval()
    reference = []
    with torch.inference_mode():
        for ix in batches_for_eval(corpus, range(len(corpus.y)), cfg['chunk_budget']):
            reference.extend(m(*pack([corpus.sequence(i) for i in ix], device)).float().cpu().tolist())
    reference = np.asarray(reference, dtype=np.float32)
    assert np.isfinite(reference).all()
    np.save(a.out/'reference-logits.npy', reference)
    save(a.out/'reference-freeze.json', dict(sha256=sha(a.out/'reference-logits.npy'), parent_sha256=PARENT_SHA))
    del m
    candidates = [dict(arm='parent', epoch=0, file=str(parent), weights_sha256=PARENT_SHA, validation=baseline)]
    total = len(plan)
    for arm in cfg['arms']:
        torch.manual_seed(cfg['seed'])
        m = model_from(parent, device)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        folder = a.out/arm; folder.mkdir()
        history = []
        timer = time.monotonic()
        ce_sum = 0.; dpo_sum = 0.
        for step, item in enumerate(plan):
            if time.monotonic()-start > cfg['wall_hours']*3600:
                save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()}, str(folder/'time-limit.safetensors'))
                raise TimeoutError('Run ceiling reached; weights retained, no extra rounds authorized.')
            m.train(); torch.manual_seed(cfg['seed']+step+1)
            warm = max(1, int(cfg['warmup_fraction']*total))
            factor = (step+1)/warm if step < warm else .1+.45*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
            opt.param_groups[0]['lr'] = cfg['learning_rate']*factor
            opt.zero_grad(set_to_none=True)
            indices=[]; ce_weights={}; dpo_weights={}
            for name, ix in item.items():
                indices.extend(ix)
                cw = .5/(32 if name.startswith('sst') else 16)
                dw = .5/32 if name.startswith('sst') else (.5/8 if name=='imdb_gold' else 0.)
                for i in ix:
                    assert i not in ce_weights, 'Repeated example in logical update'
                    ce_weights[i]=cw; dpo_weights[i]=dw
            assert abs(sum(ce_weights.values())-1)<1e-7 and abs(sum(dpo_weights.values())-1)<1e-7
            for ix in batches_for_eval(corpus, indices, cfg['chunk_budget']):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=='cuda'):
                    z=m(*pack([corpus.sequence(i) for i in ix],device)).float()
                    t=torch.as_tensor(targets[ix],device=device)
                    cw=torch.tensor([ce_weights[i] for i in ix],device=device)
                    ce=(F.binary_cross_entropy_with_logits(z,t,reduction='none')*cw).sum()
                    loss=ce
                    if arm=='joint_sft_dpo':
                        gold=corpus.y[ix]>=0
                        if gold.any():
                            mask=torch.as_tensor(gold,device=device)
                            refs=torch.as_tensor(reference[np.asarray(ix)[gold]],device=device)
                            y=torch.as_tensor(corpus.y[np.asarray(ix)[gold]],device=device)
                            dw=torch.tensor([dpo_weights[i] for i,g in zip(ix,gold) if g],device=device)
                            extra=(dpo_loss(z[mask],refs,y,cfg['dpo_beta'])*dw).sum()
                            loss=loss+cfg['dpo_weight']*extra
                            dpo_sum+=float(extra.detach())
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
                loss.backward();ce_sum+=float(ce.detach())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (step+1)%100==0:
                print('PROGRESS',json.dumps(dict(arm=arm,step=step+1,total=total,ce=ce_sum/(step+1),dpo=dpo_sum/(step+1),seconds=time.monotonic()-timer)),flush=True)
            if (step+1)%cfg['updates_per_epoch']==0:
                epoch=(step+1)//cfg['updates_per_epoch']
                path=folder/f'epoch-{epoch}.safetensors'
                save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(path))
                score=validation(m,dev,device,cfg['chunk_budget'],preds,f'{arm}-{epoch}')
                row=dict(arm=arm,epoch=epoch,step=step+1,file=str(path),weights_sha256=sha(path),validation=score,seconds=time.monotonic()-timer)
                history.append(row);candidates.append(row);save(folder/'history.json',history)
                torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),step=step+1),folder/'last-training-state.pt')
                print('EPOCH',json.dumps(row),flush=True)
        del m,opt
        if device=='cuda':torch.cuda.empty_cache()
    best=min(candidates,key=lambda r:(-r['validation']['mean_accuracy'],-r['validation']['minimum_accuracy'],r['validation']['mean_loss'],r['epoch'],r['arm']))
    save(a.out/'nomination.json',dict(selected=best,freeze_sha256=sha(a.out/'freeze.json'),selected_before_test=True))
    print('NOMINATED',json.dumps(best),flush=True)
    return best


def final(a,best,vocab):
    assert sha(Path(best['file']))==best['weights_sha256']
    save(a.out/'test-start.json',dict(nomination_sha256=sha(a.out/'nomination.json')))
    model=model_from(Path(best['file']),a.device)
    sstrows=load_split(a.archive/'full-review-sst-transfer-v1/sst','test')
    sst=TestCorpus([r.text for r in sstrows],np.array([r.label for r in sstrows]),vocab)
    assert sha(a.imdb_test)==IMDB_SHA
    table=pq.read_table(a.imdb_test).to_pydict()
    imdb=TestCorpus(table['text'],np.asarray(table['label']),vocab)
    result={};verification={}
    for name,c in [('sst',sst),('imdb',imdb)]:
        metrics,z=evaluate(model,c,range(len(c.y)),a.device,64)
        path=a.out/f'test-{name}.npz';np.savez_compressed(path,logits=z,labels=c.y)
        loaded=np.load(path)
        recount=sum(int((float(v)>0)==int(y)) for v,y in zip(loaded['logits'],loaded['labels']))
        assert recount==metrics['correct']
        result[name]=metrics
        verification[name]=dict(correct=recount,n=len(c.y),sha256=sha(path),verified=True)
        print('TEST',name,json.dumps(metrics),flush=True)
    result['mean_accuracy']=(result['imdb']['accuracy']+result['sst']['accuracy'])/2
    result['target_met']=result['mean_accuracy']>=.85
    result['baseline']={'imdb':.88144,'sst':1357/1821,'mean_accuracy':(.88144+1357/1821)/2}
    result['nomination_sha256']=sha(a.out/'nomination.json')
    result['test_reused']=True
    save(a.out/'test-results.json',result);save(a.out/'verification.json',verification)
    bundle=a.out/'selected-model';bundle.mkdir()
    shutil.copy2(best['file'],bundle/'model.safetensors');shutil.copy2(vocab,bundle/'vocab.txt')
    shutil.copy2(ROOT/'experiments/full_review_distillation_v2/model.py',bundle/'model.py')
    shutil.copy2(ROOT/'experiments/full_review_distillation_v2/inference/predict.py',bundle/'predict.py')
    save(bundle/'model.json',dict(arch=ARCH,selected_arm=best['arm'],epoch=best['epoch'],weights_sha256=best['weights_sha256'],results=result))
    with zipfile.ZipFile(a.out/'joint-sft-dpo-v1-models.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in bundle.iterdir():z.write(p,'selected-model/'+p.name)
        for arm in ('joint_sft','joint_sft_dpo'):
            for p in (a.out/arm).glob('epoch-*.safetensors'):z.write(p,arm+'/'+p.name)
        for pattern in ('test-*.npz','*.json'):
            for p in a.out.glob(pattern):
                if p.name!='private-plan.json':z.write(p,'evidence/'+p.name)
    save(a.out/'complete.json',dict(results=result,weights_archive_sha256=sha(a.out/'joint-sft-dpo-v1-models.zip')))
    print('COMPLETE',json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--imdb-test',type=Path,required=True);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=read(SOURCE/'config.json');start=time.monotonic()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    if a.device=='cuda':
        assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.30)
    c,targets,dev,parent,vocab,plan=prepare(a,cfg)
    best=train(a,cfg,c,targets,dev,parent,plan,start)
    final(a,best,vocab)

if __name__=='__main__':main()

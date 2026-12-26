import math
import os
import time

import numpy as np
import torch

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import load_split
from .model import ScratchEncoder, batchize, fit_vocab, from_local_bert, logits, save_bundle, tokenize
from .util import get_json, put_json, rss_mb, seed_all


def scores(labels, predictions):
    n = len(labels)
    p = float(accuracy_score(labels, predictions))
    z = 1.959963984540054
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p * (1-p)/n + z*z/(4*n*n)) / den
    return {'n': n, 'accuracy': p, 'macro_f1': float(f1_score(labels, predictions, labels=[0, 1], average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
            'wilson_95': [max(0., center-half), min(1., center+half)]}


def quality(stats):
    return stats['accuracy'], stats['macro_f1']


def batches(sequences, size, rng=None):
    if rng is None:
        return [list(range(i, min(i + size, len(sequences)))) for i in range(0, len(sequences), size)]
    order = rng.permutation(len(sequences)).tolist()
    step = size * 20
    out = []
    for i in range(0, len(order), step):
        pool = sorted(order[i:i+step], key=lambda k: len(sequences[k]))
        out += [pool[j:j+size] for j in range(0, len(pool), size)]
    return [out[i] for i in rng.permutation(len(out))]


@torch.inference_mode()
def predict(model, kind, seq, batch):
    model.eval()
    pred = []
    for indices in batches(seq, batch):
        ids, mask = batchize([seq[i] for i in indices])
        pred.extend(logits(model, kind, ids, mask).argmax(-1).tolist())
    return pred


def fit(a):
    config = {k: getattr(a, k) for k in (
        'kind', 'seed', 'lr', 'dropout', 'epochs', 'patience', 'batch', 'max_len',
        'vocab_cap', 'width', 'layers', 'heads', 'threads', 'benchmark_steps', 'max_seconds')}
    started = time.perf_counter()
    out = a.out
    log = out / 'run.json'
    state = out / 'resume-training.pt'
    out.mkdir(parents=True, exist_ok=True)
    if log.exists():
        if not a.resume:
            raise ValueError('Run already exists; use --resume or another output path')
        record = get_json(log)
        if config != record['config'] or record['status'] not in ('running', 'time_limit'):
            raise ValueError('Resume requires an unfinished run and identical configuration')
    else:
        record = {'id': out.name, 'config': config, 'status': 'running', 'history': [], 'best': None}
        put_json(log, record)
    seed_all(a.seed)
    train, dev = (load_split(a.data, s) for s in ('train', 'dev'))
    tx, dx = [[r.text for r in rows] for rows in (train, dev)]
    ty, dy = torch.tensor([r.label for r in train], device='cpu'), [r.label for r in dev]
    if a.kind == 'scratch':
        tokenizer = fit_vocab(tx, a.vocab_cap)
        arch = dict(vocab_size=len(tokenizer)+2, max_len=a.max_len, dropout=a.dropout,
                    width=a.width, layers=a.layers, heads=a.heads)
        model = ScratchEncoder(**arch)
        meta = {'kind': a.kind, 'max_len': a.max_len, 'arch': arch}
    else:
        model, tokenizer, info = from_local_bert(a.bert, a.dropout)
        record['initialization'] = info
        meta = {'kind': a.kind, 'max_len': a.max_len}
    model.cpu()
    record['parameters'] = sum(p.numel() for p in model.parameters())
    record['device'] = 'cpu'
    train_seq, dev_seq = (tokenize(x, a.kind, tokenizer, a.max_len) for x in (tx, dx))
    record['tokenization'] = {
        'train_at_length_cap': sum(len(x) == a.max_len for x in train_seq),
        'dev_at_length_cap': sum(len(x) == a.max_len for x in dev_seq),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume and state.exists():
        # Local optimizer state only; this file never leaves scratch space.
        snapshot = torch.load(state, map_location='cpu', weights_only=True)
        model.load_state_dict(snapshot['weights'])
        optimizer.load_state_dict(snapshot['optimizer'])
        record = snapshot['record']
    elif a.resume and record['history']:
        raise RuntimeError('Missing local resume state')
    record['status'] = 'running'
    put_json(log, record)
    lossfn = torch.nn.CrossEntropyLoss()
    done = len(record['history'])
    prior_elapsed = record.get('training_seconds', 0.)
    if a.benchmark_steps:
        # Benchmarks are reported but deliberately ineligible for model selection.
        if done:
            raise ValueError('Benchmarks cannot be resumed')
        sequence = batches(train_seq, a.batch, np.random.default_rng(a.seed))[:a.benchmark_steps]
    for epoch in range(done + 1, a.epochs + 1):
        seed_all(a.seed + epoch * 1009)
        begin = time.perf_counter()
        model.train()
        seen = 0
        loss_total = 0.
        sequence = sequence if a.benchmark_steps else batches(train_seq, a.batch, np.random.default_rng(a.seed + epoch))
        warm = max(1, len(sequence) // 10)
        for step, indices in enumerate(sequence, start=1):
            if epoch == 1 and a.kind == 'pretrained':
                optimizer.param_groups[0]['lr'] = a.lr * min(1., step/warm)
            ids, mask = batchize([train_seq[i] for i in indices])
            optimizer.zero_grad(set_to_none=True)
            loss = lossfn(logits(model, a.kind, ids, mask), ty[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            seen += len(indices)
            loss_total += loss.item() * len(indices)
        train_seconds = time.perf_counter() - begin
        if a.benchmark_steps:
            record.update(status='benchmark', benchmark={'steps': len(sequence), 'examples': seen,
                          'seconds': train_seconds, 'examples_per_second': seen / train_seconds},
                          training_seconds=round(train_seconds, 4), peak_rss_mib=rss_mb(),
                          elapsed_seconds=round(time.perf_counter()-started, 4))
            break
        val = scores(dy, predict(model, a.kind, dev_seq, a.batch))
        entry = {'epoch': epoch, 'train_loss': loss_total/seen, 'epoch_train_seconds': round(train_seconds, 4),
                 'epoch_train_dev_seconds': round(time.perf_counter()-begin, 4), 'validation': val}
        record['history'].append(entry)
        best = record['best']
        if best is None or quality(val) > quality(best['validation']):
            record['best'] = entry
            save_bundle(out / 'best' / f'epoch-{epoch}', model, tokenizer, meta)
        record['training_seconds'] = round(sum(x['epoch_train_seconds'] for x in record['history']), 4)
        record['elapsed_seconds'] = round(time.perf_counter()-started, 4)
        record['peak_rss_mib'] = max(record.get('peak_rss_mib', 0), rss_mb())
        if epoch - record['best']['epoch'] >= a.patience:
            record['status'] = 'early_stop'
        elif epoch == a.epochs:
            record['status'] = 'complete'
        elif record['training_seconds'] - prior_elapsed >= a.max_seconds:
            record['status'] = 'time_limit'
        temp = state.with_suffix('.tmp')
        torch.save({'optimizer': optimizer.state_dict(), 'weights': model.state_dict(), 'record': record}, temp)
        os.replace(temp, state)
        put_json(log, record)
        print(f"{out.name} epoch={epoch} dev_acc={val['accuracy']:.4f} dev_macro_f1={val['macro_f1']:.4f} train_s={train_seconds:.2f}", flush=True)
        if record['status'] != 'running':
            break
    put_json(log, record)

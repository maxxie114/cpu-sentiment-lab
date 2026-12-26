"""CPU distillation: benchmark, lock, cache, fit, freeze, then optional one-shot secondary evaluation."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import HASHES, SOURCE, fetch_files, load_split, sha256
from .kd_cache import (ASSETS, REVISION, TEACHER, cache, digest, identity, load_teacher,
                       predict, prepare_teacher, teacher_tokens, token_spec)
from .model import ScratchPlusEncoder, load_bundle, save_bundle
from .scratch_data import SHARD, merge, prepare, read_phrases
from .scratch_plus import KIND, assess, batches, encode, fit_vocab_rows, hashes, metrics, rank, stats, tensor_batch
from .util import cpu, get_json, put_json, rss_mb, seed_all


def utc():
    return datetime.now(timezone.utc).isoformat()


def objective(student, y, teacher, alpha, temperature, smoothing):
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError('Invalid KD hyperparameters')
    ce = F.cross_entropy(student, y, label_smoothing=smoothing)
    if not alpha:
        return ce
    if teacher is None or teacher.shape != student.shape:
        raise ValueError('Teacher logits must align with student logits')
    kl = F.kl_div(F.log_softmax(student/temperature, dim=-1),
                  F.softmax(teacher.detach()/temperature, dim=-1), reduction='batchmean')
    return (1-alpha)*ce + alpha * temperature**2 * kl


def training_records(folder):
    raw = load_split(folder/'sst', 'train')
    dev = load_split(folder/'sst', 'dev')
    roots, rows, audit = merge(raw, read_phrases(folder/SHARD), (r.text for r in dev))
    if len(rows) != 67079 or len(roots) != 6911:
        raise ValueError('Unexpected audited train sizes')
    return roots, rows, dev, audit


def model_spec(vocab, base):
    return dict(kind=KIND, max_len=base['max_len'], arch=dict(base['arch'], max_len=base['max_len'],
                vocab_size=len(vocab)+2))


def init_model(vocab, base, seed):
    seed_all(seed)
    return ScratchPlusEncoder(**model_spec(vocab, base)['arch'])


def train_batch(model, opt, data, ix, teacher, alpha, temperature, smoothing):
    ids, mask, y = tensor_batch(data, ix)
    opt.zero_grad(set_to_none=True)
    p = model(ids, mask)
    loss = objective(p, y, teacher[ix] if alpha else None, alpha, temperature, smoothing)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    return loss.item(), (p.detach().argmax(-1) == y).sum().item()


def probe_student(data, vocab, base, cfg):
    model = init_model(vocab, base, cfg['seeds'][0])
    opt = torch.optim.AdamW(model.parameters(), lr=base['optimizer']['lr'],
                            weight_decay=base['optimizer']['weight_decay'])
    probe = batches(data, base['batch'], 732)
    # Synthetic logits for timing only: no teacher/dev output or model metrics inform the budget lock.
    dummy = torch.zeros(len(data), 2)
    for ix in probe[:3]:
        train_batch(model, opt, data, ix, dummy, .75, 4, .04)
    begin = time.monotonic()
    measured = probe[3:3+cfg['probe_student_steps']]
    for ix in measured:
        train_batch(model, opt, data, ix, dummy, .75, 4, .04)
    elapsed = time.monotonic()-begin
    return dict(seconds=elapsed, steps=len(measured), rows=sum(map(len, measured)))


def choose_size(n, root_n, tp, sp, cfg, elapsed):
    runs = 1+len(cfg['pilot'])+2*(len(cfg['seeds'])-1)
    teacher = tp['seconds']/tp['rows']*cfg['teacher_projection_factor']
    student = sp['seconds']/sp['rows']*cfg['student_projection_factor']
    fixed = runs*cfg['consolidation_epochs']*root_n*student + 4000*teacher + 25
    variable = teacher+runs*cfg['expanded_epochs']*student
    available = cfg['budget_seconds']*cfg['budget_fraction_for_projection']-elapsed
    raw = math.floor((available-fixed)/variable)
    size = n if raw >= n else (raw//1000)*1000
    if size < cfg['minimum_subset']:
        raise TimeoutError('Probe projects insufficient budget for the minimum paired run')
    return dict(rows=size, full_rows=n, projected_seconds=fixed+variable*size,
                projected_teacher_seconds=teacher*size, candidates=runs, elapsed_before_lock=elapsed)


def subset(rows, n, salt):
    if n == len(rows):
        return rows
    chosen = sorted(range(len(rows)), key=lambda i: digest([salt, rows[i].id]))[:n]
    return [rows[i] for i in sorted(chosen)]


def inputs_lock(a):
    src = Path(__file__).parent
    return dict(config_sha256=sha256(a.config), base_config_sha256=sha256(a.base),
                source_sha256={n: sha256(src/n) for n in ('kd.py','kd_cache.py','data.py','model.py',
                               'scratch_data.py','scratch_plus.py','util.py')})


def summary(labels, pred):
    cm = [[0,0],[0,0]]
    for y, h in zip(labels, pred):
        cm[y][h] += 1
    return metrics(cm)


def make_cache(a, cfg, base, resume):
    begin = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    lock_path = a.out/'protocol-lock.json'
    if lock_path.exists() != resume:
        raise ValueError('Use cache for a new study, or resume-cache for the same locked study')
    if (a.out/'freeze.json').exists():
        raise ValueError('Study already frozen')
    roots, all_rows, dev, audit = training_records(a.data)
    model, tok = load_teacher(a.teacher)
    spec = token_spec(tok, cfg['teacher_max_len'])
    seq = teacher_tokens(tok, all_rows, cfg['teacher_max_len'])
    teacher_seconds = 0.
    if resume:
        lock = get_json(lock_path)
        if lock['inputs'] != inputs_lock(a) or lock['tokenization'] != spec:
            raise ValueError('Changed protocol inputs')
        # Charge prior invocations (including interrupted work) before allowing a retry.
        spent_file = a.out/'cache-compute.json'
        if not spent_file.exists():
            raise ValueError('Unaccounted prior compute; no budget-safe resume')
        spent = get_json(spent_file)['elapsed_seconds']
    else:
        warm_seq = [seq[i] for i in range(32)]
        warm_start = time.monotonic()
        predict(model, tok, warm_seq, cfg['teacher_batch'])
        warm_seconds = time.monotonic()-warm_start
        # Strata are teacher token lengths, not labels or observed results.
        ordered = sorted(range(len(seq)), key=lambda i: len(seq[i]))
        n = cfg['probe_train_rows']
        probe_ix = [ordered[(2*i+1)*len(seq)//(2*n)] for i in range(n)]
        t0 = time.monotonic()
        predict(model, tok, [seq[i] for i in probe_ix], cfg['teacher_batch'])
        tp = dict(rows=n, seconds=time.monotonic()-t0, warmup_seconds=warm_seconds)
        teacher_seconds = warm_seconds+tp['seconds']
        vocab = fit_vocab_rows(all_rows, base)
        sp = probe_student(encode(all_rows, vocab, base['max_len']), vocab, base, cfg)
        allocation = choose_size(len(all_rows), len(roots), tp, sp, cfg, time.monotonic()-begin)
        lock = dict(inputs=inputs_lock(a), tokenization=spec, allocation=allocation, teacher_probe=tp,
                    student_probe=sp, cached_at_protocol_lock=False, locked_at_utc=utc())
        put_json(lock_path, lock)
        print(json.dumps(lock), flush=True)
        spent = 0.
        audit['full_train_student_stats'] = stats(all_rows, vocab, base['max_len'])
        put_json(a.out/'data-audit.json', audit)
    rows = subset(all_rows, lock['allocation']['rows'], cfg['subset_salt'])
    if len(rows) != len(all_rows):
        seq = teacher_tokens(tok, rows, cfg['teacher_max_len'])
    binding = identity(rows, spec)
    deadline = begin+cfg['budget_seconds']-spent-30
    finished = False
    try:
        def score(tokens):
            nonlocal teacher_seconds
            t0 = time.monotonic()
            try:
                return predict(model, tok, tokens, cfg['teacher_batch'], deadline)
            finally:
                teacher_seconds += time.monotonic()-t0
        cache(a.out/'teacher-train', binding, seq, score, cfg['cache_chunk_size'])
        if not (a.out/'teacher-dev.json').exists():
            labels = [r.label for r in dev]
            pred = score(teacher_tokens(tok, dev, cfg['teacher_max_len'])).argmax(-1).tolist()
            put_json(a.out/'teacher-dev.json', dict(summary(labels, pred),
                     parameters=sum(p.numel() for p in model.parameters()),
                     upstream=TEACHER, revision=REVISION))
        finished = True
    finally:
        old_teacher = get_json(spent_file)['teacher_forward_wall_seconds'] if resume else 0.
        put_json(a.out/'cache-compute.json', dict(elapsed_seconds=spent+time.monotonic()-begin,
                 teacher_forward_wall_seconds=old_teacher+teacher_seconds, peak_rss_mib=rss_mb(), completed=finished))


def fit_phase(model, data, teacher, dev, a, base, *, phase, epochs, seed, alpha, temperature,
              deadline, bundle, meta, history, history_path):
    oc = base['optimizer']
    lr = oc['lr'] if phase == 'expanded' else base['consolidation_lr']
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=oc['weight_decay'])
    batch = base['batch']
    steps = math.ceil(len(data)/batch)
    warm = max(1, round(epochs*steps*oc['warmup_fraction']))
    best = None
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        model.train()
        seed_phase = seed*1000+epoch
        seed_all(seed_phase)
        correct = 0
        loss_total = 0.
        for step_i, ix in enumerate(batches(data, batch, seed_phase)):
            if time.monotonic() >= deadline:
                raise TimeoutError('Student compute budget reached')
            step = (epoch-1)*steps+step_i
            floor = oc['min_lr_ratio']
            ratio = ((step+1)/warm if step < warm else floor+(1-floor)*.5*(1+math.cos(
                math.pi*(step-warm)/max(1,epochs*steps-warm-1))))
            opt.param_groups[0]['lr'] = lr*ratio
            loss, hits = train_batch(model, opt, data, ix, teacher, alpha, temperature, oc['label_smoothing'])
            correct += hits
            loss_total += loss*len(ix)
        train_seconds = time.monotonic()-start
        row = dict(phase=phase, epoch=epoch, dev=assess(model, dev, batch), updates=steps,
                   training_seconds=train_seconds, wall_seconds=time.monotonic()-start,
                   train_accuracy=correct/len(data), objective=loss_total/len(data), rows=len(data))
        history.append(row)
        if best is None or rank(row) > rank(best):
            best = row
            save_bundle(bundle, model, meta['vocab'], dict(meta['bundle_meta'], phase=phase, epoch=epoch))
        put_json(history_path, history)
        print(f'{bundle.parent.name} {phase} e{epoch}: dev={row["dev"]["accuracy"]:.6f} train_s={train_seconds:.2f}', flush=True)
    return dict(best, bundle=bundle.relative_to(a.out).as_posix())


def training(a, cfg, base):
    begin = time.monotonic()
    lock = get_json(a.out/'protocol-lock.json')
    compute = get_json(a.out/'cache-compute.json')
    if lock['inputs'] != inputs_lock(a) or not compute['completed'] or (a.out/'attempts.json').exists():
        raise ValueError('Locked protocol/cache mismatch, or training already attempted')
    deadline = begin + cfg['budget_seconds']-compute['elapsed_seconds']-60
    roots, full, dev_rows, _ = training_records(a.data)
    selected = subset(full, lock['allocation']['rows'], cfg['subset_salt'])
    binding = identity(selected, lock['tokenization'])
    teacher = cache(a.out/'teacher-train', binding, chunk_size=cfg['cache_chunk_size'])
    vocab = fit_vocab_rows(selected, base)
    expanded, root_data, dev = (encode(r, vocab, base['max_len']) for r in (selected, roots, dev_rows))
    manifest_path = a.out/'teacher-train'/'manifest.json'
    cache_info = dict(manifest_sha256=sha256(manifest_path), rows_sha256=digest(binding['rows']),
                      chunks=get_json(manifest_path)['chunks'], rows=len(selected), tokenization=lock['tokenization'])
    put_json(a.out/'cache-summary.json', cache_info)
    audit = get_json(a.out/'data-audit.json')
    put_json(a.out/'fit-data.json', dict(expanded=stats(selected, vocab, base['max_len']),
             roots=stats(roots, vocab, base['max_len']), dev=stats(dev_rows, vocab, base['max_len']),
             audit_sha256=sha256(a.out/'data-audit.json'), rows_sha256=cache_info['rows_sha256'],
             historical_expanded_rows=audit['expanded']['n']))
    attempts = []
    def run(alpha, temperature, seed):
        name = f'kd-a{alpha:g}-t{temperature:g}-s{seed}' if alpha else f'ce-s{seed}'
        dest = a.out/'runs'/name
        hpath = dest/'history.json'
        rec = dict(name=name, alpha=alpha, temperature=temperature, seed=seed, status='running')
        attempts.append(rec)
        put_json(a.out/'attempts.json', attempts)
        started = time.monotonic()
        try:
            model = init_model(vocab, base, seed)
            spec = model_spec(vocab, base)
            meta = dict(vocab=vocab, bundle_meta=dict(spec, distillation=dict(version=1, alpha=alpha,
                         temperature=temperature, seed=seed, teacher=TEACHER if alpha else None,
                         teacher_revision=REVISION if alpha else None, initialized='random',
                         consolidation='CE-only', study='cpu-kd-v1')))
            params = sum(p.numel() for p in model.parameters())
            history = []
            common = dict(a=a, base=base, dev=dev, seed=seed, temperature=temperature,
                          deadline=deadline, meta=meta, history=history, history_path=hpath)
            pre = fit_phase(model, expanded, teacher, alpha=alpha, phase='expanded',
                            epochs=cfg['expanded_epochs'], bundle=dest/'expanded', **common)
            model, _, _ = load_bundle(a.out/pre['bundle'])
            con = fit_phase(model, root_data, None, alpha=0, phase='consolidate',
                            epochs=cfg['consolidation_epochs'], bundle=dest/'consolidate', **common)
            best = max([pre,con], key=rank)
            rec.update(best, status='complete', parameters=params, updates=sum(r['updates'] for r in history),
                       training_seconds=sum(r['training_seconds'] for r in history))
        except Exception as e:
            rec.update(status='failed', error=f'{type(e).__name__}: {e}')
            raise
        finally:
            rec['wall_seconds'] = time.monotonic()-started
            put_json(a.out/'attempts.json', attempts)
        return rec
    s0, *rest = cfg['seeds']
    ce = [run(0, 1, s0)]
    pilot = [run(alpha, temp, s0) for alpha, temp in cfg['pilot']]
    recipe = max(pilot, key=rank)
    kd = [recipe]
    put_json(a.out/'pilot-selection.json', dict(name=recipe['name'], rule='dev accuracy, macro F1, config order'))
    for seed in rest:
        ce.append(run(0, 1, seed))
        kd.append(run(recipe['alpha'], recipe['temperature'], seed))
    def freeze_arm(runs):
        chosen = sorted(runs, key=lambda r: (*rank(r), r['seed']))[len(runs)//2]
        return dict(selected=chosen, seeds=runs, bundle_sha256=hashes(a.out/chosen['bundle']),
                    dev_mean=statistics.mean(r['dev']['accuracy'] for r in runs),
                    dev_sd=statistics.stdev(r['dev']['accuracy'] for r in runs))
    freeze = dict(inputs=inputs_lock(a), frozen_at_utc=utc(), kd=freeze_arm(kd), ce=freeze_arm(ce),
                  assets=ASSETS, revision=REVISION, peak_student_rss_mib=rss_mb(),
                  python=platform.python_version(), torch=torch.__version__,
                  hashed_reports={name:sha256(a.out/name) for name in ('attempts.json', 'data-audit.json',
                     'fit-data.json','teacher-dev.json','protocol-lock.json','cache-summary.json','cache-compute.json',
                     'pilot-selection.json')},
                  student_elapsed_seconds=time.monotonic()-begin,
                  student_update_seconds=sum(r['training_seconds'] for r in attempts))
    put_json(a.out/'freeze.json', freeze)
    print(f'Frozen: {sha256(a.out/"freeze.json")}', flush=True)


@torch.inference_mode()
def student_predict(model, data, batch):
    out = []
    for ix in batches(data, batch):
        ids, mask, _ = tensor_batch(data, ix)
        out.extend(model(ids, mask).argmax(-1).tolist())
    return out


def paired(labels, a, b, cfg):
    ac, bc = np.equal(a, labels), np.equal(b, labels)
    a_only = int((ac & ~bc).sum())
    b_only = int((bc & ~ac).sum())
    n = len(labels)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    # Multinomial resampling of the three paired row outcomes is exactly the
    # conditional nonparametric paired row bootstrap for an accuracy difference.
    counts = rng.multinomial(n, [a_only/n, b_only/n, (n-a_only-b_only)/n], cfg['bootstrap_replicates'])
    ci = np.quantile((counts[:,0]-counts[:,1])/n, [.025,.975]).tolist()
    return dict(accuracy_delta=(a_only-b_only)/n, a_only_correct=a_only, b_only_correct=b_only,
                paired_row_bootstrap_95=ci, seed=cfg['bootstrap_seed'], replicates=cfg['bootstrap_replicates'])


def secondary(a, cfg, base):
    begin = time.monotonic()
    path = a.out/'freeze.json'
    freeze = get_json(path)
    if (freeze['inputs'] != inputs_lock(a) or freeze['assets'] != ASSETS or freeze['revision'] != REVISION
            or any(sha256(a.out/n) != h for n, h in freeze['hashed_reports'].items())):
        raise ValueError('Frozen inputs or reports changed')
    if (a.out/'secondary-opened.json').exists():
        raise ValueError('Secondary test already opened')
    models = {}
    for arm in ('kd','ce'):
        bundle = a.out/freeze[arm]['selected']['bundle']
        if hashes(bundle) != freeze[arm]['bundle_sha256']:
            raise ValueError('Frozen bundle changed')
        models[arm] = load_bundle(bundle)
    teacher, tok = load_teacher(a.teacher)
    spec = token_spec(tok, cfg['teacher_max_len'])
    if spec != get_json(a.out/'protocol-lock.json')['tokenization']:
        raise ValueError('Teacher tokenizer differs from freeze')
    compute = get_json(a.out/'cache-compute.json')
    deadline = begin+cfg['budget_seconds']-compute['elapsed_seconds']-freeze['student_elapsed_seconds']
    if time.monotonic()+15 >= deadline:
        raise TimeoutError('Insufficient budget for secondary evaluation')
    with (a.out/'secondary-opened.json').open('x') as marker:
        json.dump(dict(freeze_sha256=sha256(path), opened_at_utc=utc()), marker)
    fetch_files(a.data/'sst', SOURCE, {k:v for k,v in HASHES.items() if k.endswith('.test')})
    test = load_split(a.data/'sst', 'test')
    labels = [r.label for r in test]
    pred = {arm:student_predict(m, encode(test, voc, meta['max_len']), base['batch'])
            for arm,(m,voc,meta) in models.items()}
    t0 = time.monotonic()
    pred['teacher'] = predict(teacher, tok, teacher_tokens(tok, test, cfg['teacher_max_len']),
                              cfg['teacher_batch'], deadline).argmax(-1).tolist()
    teacher_seconds = time.monotonic()-t0
    result = dict(freeze_sha256=sha256(path), metrics={k:summary(labels,v) for k,v in pred.items()},
                  paired={f'{x}_minus_{y}':paired(labels,pred[x],pred[y],cfg)
                          for x,y in [('kd','ce'),('teacher','kd'),('teacher','ce')]},
                  teacher_seconds=teacher_seconds, elapsed_seconds=time.monotonic()-begin,
                  peak_rss_mib=rss_mb(), known_benchmark=True, historical_train_test_duplicate_groups=2)
    put_json(a.out/'secondary.json', result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare','cache','resume-cache','train','secondary'])
    p.add_argument('--config', type=Path, default=Path('configs/kd-prespecified.json'))
    p.add_argument('--base', type=Path, default=Path('configs/scratch-plus.json'))
    for name in ('data','teacher','out'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    cfg, base = get_json(a.config), get_json(a.base)
    cpu(cfg['threads'])
    if a.action == 'prepare':
        prepare(a.data)
        prepare_teacher(a.teacher)
    elif a.action in ('cache','resume-cache'):
        make_cache(a, cfg, base, a.action=='resume-cache')
    elif a.action == 'train':
        training(a, cfg, base)
    else:
        secondary(a, cfg, base)


if __name__ == '__main__':
    main()

"""CPU-only, train/dev-only supervised and categorical GRPO-style refinement."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import HASHES, SOURCE, fetch_files, load_split, sha256
from .model import batchize, load_bundle, save_bundle, tokenize
from .rft_objective import clipped_surrogate, exact_kl, frozen_reference, sample_actions
from .train import batches, scores


SPLITS = ('train', 'dev')


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def runtime(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    # Avoid different fused execution paths at rollout/eval versus gradient updates.
    torch.backends.mha.set_fastpath_enabled(False)
    return {'torch': str(torch.__version__), 'python': platform.python_version(),
            'numpy': np.__version__, 'device': 'cpu', 'threads': threads}


def prepared(rows, vocab, meta):
    return (tokenize([r.text for r in rows], 'scratch', vocab, meta['max_len']),
            torch.tensor([r.label for r in rows], dtype=torch.long))


@torch.no_grad()
def validate(policy, dev, batch):
    seq, y = dev
    preds, nll = [], 0.
    for i in range(0, len(seq), batch):
        value = policy(*batchize(seq[i:i + batch]))
        nll += F.cross_entropy(value, y[i:i + batch], reduction='sum').item()
        preds.extend(value.argmax(-1).tolist())
    return dict(scores(y.tolist(), preds), nll=nll / len(y))


def rollout_schedule(seq, conf, seed):
    order = batches(seq, conf['batch'], np.random.default_rng(seed))
    width = conf['rollout_batches']
    if len(order) < width:
        return [order]
    # Avoid a tiny tail rollout. The canonical 173 batches become 42x4 + 1x5.
    starts = list(range(0, len(order) - width + 1, width))
    return [order[a:b] for a, b in zip(starts, starts[1:] + [len(order)])]


def optimize_rollout(policy, ref, optim, train, groups, conf, method, seed, index):
    seq, labels = train
    data = [(batchize([seq[i] for i in inds]), labels[inds]) for inds in groups]
    rng = torch.Generator().manual_seed(seed * 1_000_003 + index)
    rl = ref is not None
    cached = []
    if rl:
        with torch.no_grad():
            for inputs, target in data:
                old = policy(*inputs).log_softmax(-1)
                r = sample_actions(old, target, conf['group_size'], conf['advantage_epsilon'], rng)
                cached.append((*r, ref(*inputs).log_softmax(-1)))
    history = []
    for pass_id in range(conf['optimization_passes']):
        # Independent of action RNG and shared across methods; pass 0 indexes in order.
        order = list(range(len(data))) if pass_id == 0 else np.random.default_rng(
            [seed, index, pass_id]).permutation(len(data)).tolist()
        for k in order:
            inputs, target = data[k]
            curr = policy(*inputs).log_softmax(-1)
            ce = F.nll_loss(curr, target) if method['ce_anchor'] else None
            row = {'rollout': index, 'pass': pass_id + 1, 'minibatch': k,
                   'n': len(target), 'entropy': -(curr.exp() * curr).sum(-1).mean().item()}
            if rl:
                actions, old, advantage, rewards, zero, reference = cached[k]
                pg, clip, active = clipped_surrogate(curr.gather(1, actions), old, advantage, conf['clip_epsilon'])
                kl = exact_kl(curr, reference)
                loss = pg + method['kl'] * kl
                row.update(pg=pg.item(), kl=kl.item(), clip_fraction=clip.item(),
                           active_clip_fraction=active.item(), rollout_reward=rewards.mean().item(),
                           zero_group_fraction=zero.float().mean().item())
                # Logged once per minibatch on its final reuse, for data accounting.
                if pass_id == conf['optimization_passes'] - 1:
                    row['unique_rollout_actions'] = actions.numel()
            if ce is not None:
                row['ce'] = ce.item()
                loss = loss + method['ce_anchor'] * ce if rl else ce
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at rollout {index}, minibatch {k}')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), conf['max_grad_norm'], error_if_nonfinite=True)
            optim.step()
            row.update(loss=loss.item(), grad_norm=grad.item())
            history.append(row)
    return history


def run(policy, vocab, meta, train, dev, conf, name, seed, out, *, resume=False,
        stop_after=None, provenance=None):
    out.mkdir(parents=True, exist_ok=True)
    state_path, log_path = out / 'resume.pt', out / 'run.json'
    if state_path.exists() != resume or (log_path.exists() and not resume):
        raise ValueError('Use an empty run directory or --resume with an existing local checkpoint')
    policy.eval().requires_grad_(True)
    method = conf['methods'][name]
    ref = None if name == 'ce' else frozen_reference(policy)
    optim = torch.optim.AdamW(policy.parameters(), lr=method['lr'], weight_decay=conf['weight_decay'])
    schedule = rollout_schedule(train[0], conf, seed)
    identity = {'config': conf, 'seed': seed, 'method': name, 'provenance': provenance}
    record = {**identity, 'status': 'running', 'milestones': [], 'updates': [],
              'training_seconds': 0., 'evaluation_seconds': 0., 'rollouts_total': len(schedule),
              'train_n': len(train[0]), 'dev_n': len(dev[0])}
    done = 0
    if resume:
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        record = state['record']
        if any(record[k] != v for k, v in identity.items()) or record['status'] == 'complete':
            raise ValueError('Resume requires an incomplete run with identical config and provenance')
        done = state['rollouts']
        policy.load_state_dict(state['model'], strict=True)
        optim.load_state_dict(state['optimizer'])
    else:
        write_json(log_path, record)
    interval = conf['eval_every_rollouts']
    end = len(schedule) if stop_after is None else stop_after
    if not done < end <= len(schedule) or (end != len(schedule) and end % interval):
        raise ValueError('Stop point must advance to a scheduled dev milestone')
    for j in range(done, end):
        started = time.perf_counter()
        steps = optimize_rollout(policy, ref, optim, train, schedule[j], conf, method, seed, j + 1)
        record['training_seconds'] += time.perf_counter() - started
        record['updates'].extend(steps)
        step = j + 1
        if step % interval and step != len(schedule):
            continue
        started = time.perf_counter()
        val = validate(policy, dev, conf['batch'])
        record['evaluation_seconds'] += time.perf_counter() - started
        milestone = {'rollouts': step, 'optimizer_steps': len(record['updates']), 'validation': val}
        record['milestones'].append(milestone)
        record['status'] = 'complete' if step == len(schedule) else ('paused' if step == end else 'running')
        save_bundle(out / f'rollout-{step}', policy, vocab, meta)
        temp = state_path.with_suffix('.tmp')
        torch.save({'rollouts': step, 'model': policy.state_dict(), 'optimizer': optim.state_dict(),
                    'record': record}, temp)
        os.replace(temp, state_path)
        write_json(log_path, record)
        print(f'{name} s{seed} rollouts={step}/{len(schedule)} updates={len(record["updates"])} '
              f'dev={val["accuracy"]:.4%} train_s={record["training_seconds"]:.2f}', flush=True)
    return record


def summarize(records, baseline, conf):
    mean = lambda values: sum(values) / len(values)
    def comparison(method, entries, step):
        r = {x['seed']: x for x in entries}
        seeds = conf['seeds']
        vals = {s: next(m['validation'] for m in r[s]['milestones'] if m['rollouts'] == step) for s in seeds}
        changes = [vals[s]['accuracy'] - baseline['accuracy'] for s in seeds]
        return {'method': method, 'rollouts': step, 'by_seed': vals,
                'mean_accuracy': mean([v['accuracy'] for v in vals.values()]),
                'mean_macro_f1': mean([v['macro_f1'] for v in vals.values()]),
                'delta_vs_frozen_by_seed': dict(zip(seeds, changes)), 'mean_delta_vs_frozen': mean(changes)}
    groups = {name: [r for r in records if r['method'] == name] for name in conf['methods']}
    if any(sorted(r['seed'] for r in rs) != sorted(conf['seeds']) or
           not all(r['status'] == 'complete' for r in rs) for rs in groups.values()):
        raise ValueError('Full paired suite is required for selection')
    steps = [m['rollouts'] for m in records[0]['milestones']]
    grid = [comparison(k, v, step) for k, v in groups.items() for step in steps]
    ce = {x['rollouts']: x for x in grid if x['method'] == 'ce'}
    for x in grid:
        d = {s: x['by_seed'][s]['accuracy'] - ce[x['rollouts']]['by_seed'][s]['accuracy'] for s in conf['seeds']}
        x.update(delta_vs_same_step_ce_by_seed=d, mean_delta_vs_same_step_ce=mean(list(d.values())))
    key = lambda x: (x['mean_accuracy'], x['mean_macro_f1'], -x['rollouts'])
    winners = {k: max((x for x in grid if x['method'] == k), key=key) for k in groups}
    selected = max(winners.values(), key=key)
    seed = max(conf['seeds'], key=lambda s: (selected['by_seed'][s]['accuracy'], selected['by_seed'][s]['macro_f1'], -s))
    individual = max(((x, s) for x in grid for s in conf['seeds']), key=lambda z: (
        z[0]['by_seed'][z[1]]['accuracy'], z[0]['by_seed'][z[1]]['macro_f1'], -z[0]['rollouts'], -z[1]))
    accounting = []
    for r in records:
        u = r['updates']
        last = [v for v in u if v['pass'] == conf['optimization_passes']]
        def weighted(rows, k):
            subset = [v for v in rows if k in v]
            return (sum(v[k] * v['n'] for v in subset) / sum(v['n'] for v in subset)) if subset else None
        accounting.append({'method': r['method'], 'seed': r['seed'], 'optimizer_steps': len(u),
                           'distinct_rollout_examples': sum(v['n'] for v in last),
                           'optimizer_example_visits': sum(v['n'] for v in u),
                           'unique_sampled_actions': sum(v.get('unique_rollout_actions', 0) for v in last),
                           'training_seconds': r['training_seconds'], 'evaluation_seconds': r['evaluation_seconds'],
                           'rollout_means': {k: weighted(last, k) for k in ('rollout_reward', 'zero_group_fraction')},
                           'update_means': {k: weighted(u, k) for k in ('kl', 'entropy', 'grad_norm', 'ce')},
                           'by_pass': {p: {k: weighted([v for v in u if v['pass'] == p], k)
                                           for k in ('clip_fraction', 'active_clip_fraction')}
                                       for p in range(1, conf['optimization_passes'] + 1)}})
    xi, si = individual
    return {'baseline_validation': baseline, 'selection_grid': grid, 'best_shared_milestone_by_method': winners,
            'endpoints': [x for x in grid if x['rollouts'] == steps[-1]],
            'selected': {'method': selected['method'], 'rollouts': selected['rollouts'], 'seed': seed,
                         'validation': selected['by_seed'][seed],
                         'mean_accuracy': selected['mean_accuracy'],
                         'beats_frozen_mean': selected['mean_accuracy'] > baseline['accuracy']},
            'best_individual_exploratory': {'method': xi['method'], 'rollouts': xi['rollouts'], 'seed': si,
                                            'validation': xi['by_seed'][si]},
            'accounting': accounting, 'training_seconds_total': sum(r['training_seconds'] for r in records)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('fetch', 'suite', 'run'))
    for k in ('config', 'data', 'original', 'out'):
        p.add_argument('--' + k, type=Path)
    p.add_argument('--method')
    p.add_argument('--seed', type=int)
    p.add_argument('--resume', action='store_true', help='Resume a local checkpoint from an interrupted milestone')
    p.add_argument('--stop-after-rollouts', type=int)
    a = p.parse_args(argv)
    if a.data is None:
        p.error('--data is required')
    split_hashes = {k: v for k, v in HASHES.items() if k.rsplit('.', 1)[1] in SPLITS}
    if a.command == 'fetch':
        fetch_files(a.data, SOURCE, split_hashes)
        return
    if None in (a.config, a.original, a.out):
        p.error('--config, --original and --out are required')
    conf = read_json(a.config)
    runenv = runtime(conf['threads'])
    if a.command == 'run' and (a.method not in conf['methods'] or a.seed not in conf['seeds']):
        p.error('specify a configured --method and --seed')
    if a.command == 'suite' and any((a.method, a.seed, a.resume, a.stop_after_rollouts is not None)):
        p.error('run-specific flags are only valid for run')
    hashes = {k: sha256(a.original / k) for k in ('model.safetensors', 'model.json', 'vocab.json')}
    if hashes != conf['original']:
        p.error('original checkpoint or metadata SHA256 mismatch')
    provenance = {'original': hashes, 'sst': split_hashes, 'runtime': runenv}
    orig, vocab, meta = load_bundle(a.original)
    train, dev = (prepared(load_split(a.data, s), vocab, meta) for s in SPLITS)
    if a.command == 'run':
        run(orig, vocab, meta, train, dev, conf, a.method, a.seed, a.out,
            stop_after=a.stop_after_rollouts, resume=a.resume, provenance=provenance)
        return
    if a.out.exists() and any(a.out.iterdir()):
        p.error('suite requires an empty output directory')
    a.out.mkdir(parents=True, exist_ok=True)
    suite_clock = time.perf_counter()
    baseline_clock = time.perf_counter()
    baseline = validate(orig.eval().requires_grad_(False), dev, conf['batch'])
    original_seconds = time.perf_counter() - baseline_clock
    write_json(a.out / 'config.json', conf)
    write_json(a.out / 'provenance.json', provenance)
    write_json(a.out / 'baseline.json', {'validation': baseline, 'evaluation_seconds': original_seconds,
                                       'optimizer_steps': 0, 'training_example_visits': 0})
    print(f'unchanged scratch dev={baseline["accuracy"]:.4%}', flush=True)
    records, failures = [], []
    manifest = a.out / 'suite.json'
    for seed in conf['seeds']:
        for name in conf['methods']:
            run_id = f'{name}-s{seed}'
            try:
                policy, _, _ = load_bundle(a.original)
                records.append(run(policy, vocab, meta, train, dev, conf, name, seed,
                                   a.out / run_id, provenance=provenance))
            except Exception as e:
                failures.append({'run_id': run_id, 'type': type(e).__name__, 'message': str(e)})
                print(f'FAILED {run_id}: {type(e).__name__}: {e}', flush=True)
            spent = sum(r['training_seconds'] for r in records)
            exceeded = spent > conf['initial_training_budget_seconds']
            write_json(manifest, {'completed': [f'{r["method"]}-s{r["seed"]}' for r in records],
                                  'failures': failures, 'training_seconds_completed_runs': spent,
                                  'initial_budget_exceeded': exceeded,
                                  'suite_wall_seconds': time.perf_counter() - suite_clock})
    if failures:
        raise SystemExit('Suite incomplete; see suite.json and stdout')
    write_json(a.out / 'metrics.json', summarize(records, baseline, conf))


if __name__ == '__main__':
    main()

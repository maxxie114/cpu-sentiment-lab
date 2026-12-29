"""Frozen five-arm local study; all selection uses development data only."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'phrase_set_transformer_v1'
sys.path.append(str(SOURCE))
from expert_model import ExpertTransformer, pack
from patterns import generate, fingerprint
from tokenizer import encode
from prepare import read, save, sha
import train as helpers


def rank(row, teacher):
    v = row['validation']
    return (-min(v[d]['accuracy'] - teacher[d]['accuracy'] for d in ('imdb', 'sst')),
            -v['mean_accuracy'], v['mean_loss'], row['name'])


@torch.inference_mode()
def diagnostic(model, rows, sequences, output):
    model.eval()
    logits = []
    for start in range(0, len(rows), 32):
        logits.extend(model(pack(sequences[start:start+32], 'cuda')).float().cpu().tolist())
    y = np.array([r['label'] for r in rows])
    z = np.asarray(logits)
    np.savez_compressed(output, logits=z, labels=y)
    slices = {}
    for key in ('family', 'neutral_sentences'):
        slices[key] = {}
        for value in sorted(set(r[key] for r in rows)):
            mask = np.array([r[key] == value for r in rows])
            slices[key][str(value)] = {'n': int(mask.sum()), 'correct': int(((z > 0) == y)[mask].sum())}
    return dict(n=len(y), correct=int(((z > 0) == y).sum()), accuracy=float(((z > 0) == y).mean()), slices=slices)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    parent = read(a.parent / 'training-freeze.json')
    arch = parent['arch']
    initial = a.parent / 'checkpoints/refine-1.0-1000.safetensors'
    assert sha(initial) == '9e18e8e264775b777da22dbcf705dd356d87e3e98fd0c66adefb76b72fc77b1e'
    freeze = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        seed=20270102, steps=1000, average_steps=[500, 750, 1000], arch=arch,
        backbone_lr=.00002, head_lr=.0002, minimum_correct={'imdb': 2873, 'sst': 702},
        initial_sha256=sha(initial), parent_freeze_sha256=sha(a.parent / 'training-freeze.json'),
        parent_data_sha256=sha(a.parent / 'data/ready.json'),
        sources={f.name: sha(f) for f in HERE.iterdir() if f.suffix in ('.py', '.md')},
        helper_sources={n: sha(SOURCE/n) for n in ('train.py', 'prepare.py', 'model.py', 'tokenizer.py')},
        test_accessed=False)
    save(a.out / 'freeze.json', freeze)
    c = helpers.Corpus(a.parent / 'data')
    vocab = read(a.parent / 'data/vocab.json')
    generated = generate()
    excluded = set()
    for domain in ('sst_dev', 'imdb_dev'):
        excluded.update(fingerprint(c.seq(i)) for i in range(*c.info['groups'][domain]))
    # Reject EVERY member of a contradictory token-equivalence class. Keeping the
    # first label would silently choose arbitrary supervision for identical input.
    tokenized = {}; label_sets = {}; examples = {}
    for split, rows in generated.items():
        tokenized[split] = []
        for row in rows:
            ids = encode(row['text'], vocab); key = fingerprint(ids)
            tokenized[split].append((row, ids, key))
            label_sets.setdefault(key, set()).add(row['label'])
            examples.setdefault(key, []).append(row)
    ambiguous = {k for k,v in label_sets.items() if len(v) > 1}
    save(a.out/'ambiguous-pattern-examples.json', [examples[k] for k in sorted(ambiguous)[:10]])
    seen = {}; kept = {}; encoded = {}; collisions = {}; ambiguous_rows = {}
    for split in ('train', 'heldout'):
        kept[split] = []; encoded[split] = []; removed = 0
        ambiguous_rows[split] = 0
        for row, ids, key in tokenized[split]:
            if key in ambiguous:
                ambiguous_rows[split] += 1; removed += 1; continue
            if key in seen or key in excluded:
                removed += 1; continue
            seen[key] = row['label']; kept[split].append(row); encoded[split].append(ids)
        collisions[split] = removed
        (a.out / f'patterns-{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in kept[split]))
    assert len(kept['train']) >= 2000 and len(kept['heldout']) >= 500
    save(a.out / 'pattern-audit.json', dict(generated={k: len(v) for k,v in generated.items()},
        retained={k: len(v) for k,v in kept.items()}, removed=collisions,
        ambiguous_token_classes=len(ambiguous), ambiguous_rows=ambiguous_rows,
        hashes={k: sha(a.out/f'patterns-{k}.jsonl') for k in kept},
        weak_labels=True, test_data_used=False))
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.30)
    initial_state = load_file(str(initial))
    torch.manual_seed(freeze['seed'])
    baseline = ExpertTransformer(arch, 1).cuda(); baseline.load_parent(initial_state)
    save(a.out / 'parent-pattern-diagnostic.json', diagnostic(baseline, kept['heldout'], encoded['heldout'], a.out/'parent-patterns.npz'))
    del baseline
    candidates = []
    teacher_metrics = c.info['teacher_validation']
    arms = [('control', 1, False), ('patterns', 1, True), ('experts', 2, False), ('combined', 2, True)]
    for arm_index in range(5):
        distilled_teacher = None
        teacher_record = None
        if arm_index < 4:
            name, n_experts, use_patterns = arms[arm_index]
        else:
            teacher_record = min([r for r in candidates if r['experts'] == 2], key=lambda r: rank(r, teacher_metrics))
            name, n_experts, use_patterns = 'compressed', 1, teacher_record['patterns']
            distilled_teacher = ExpertTransformer(arch, 2).cuda()
            assert sha(Path(teacher_record['file'])) == teacher_record['weights_sha256']
            distilled_teacher.load_state_dict(load_file(teacher_record['file']))
            distilled_teacher.eval().requires_grad_(False)
            save(a.out/'compression-teacher.json', teacher_record)
        torch.manual_seed(freeze['seed'])
        model = ExpertTransformer(arch, n_experts).cuda(); model.load_parent(initial_state)
        folder = a.out / name; folder.mkdir()
        base = [v for k,v in model.named_parameters() if not k.startswith(('experts.', 'router.'))]
        extra = list(model.experts.parameters()) + list(model.router.parameters())
        opt = torch.optim.AdamW([{'params': base, 'lr': freeze['backbone_lr']}, {'params': extra, 'lr': freeze['head_lr']}], weight_decay=.001)
        pools = helpers.Pools({k:c.info['groups'][k] for k in parent['config']['logical_batch']}, freeze['seed'])
        rng = np.random.default_rng(freeze['seed'] + 1)
        history = []; running = 0.; tic = time.monotonic()
        for step in range(freeze['steps']):
            if time.monotonic()-start > 2700:
                raise TimeoutError('45-minute study ceiling; preserve partial records')
            model.train(); opt.zero_grad(set_to_none=True)
            indices = []; domains = {}
            for group, count in parent['config']['logical_batch'].items():
                batch = pools.take(group, count); indices.extend(batch)
                domains.update({i: 0 if group.startswith('sst') else 1 for i in batch})
            for ix in helpers.batches(c, indices, 16384):
                ids = pack([c.seq(i) for i in ix], 'cuda')
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    z, specialist, routing = model(ids, details=True)
                    z = z.float(); specialist = specialist.float(); routing = routing.float()
                    t = torch.as_tensor(np.clip(c.teacher[ix], -8, 8), device='cuda')
                    gold = torch.as_tensor(c.y[ix], dtype=torch.float32, device='cuda')
                    y = torch.where(gold >= 0, gold, torch.sigmoid(t))
                    losses = F.binary_cross_entropy_with_logits(z, y, reduction='none') + (z-t)**2
                    if n_experts == 2:
                        domain = torch.tensor([domains[i] for i in ix], device='cuda')
                        selected = specialist.gather(1, domain[:, None]).squeeze(1)
                        losses = losses + .1*F.binary_cross_entropy_with_logits(selected, y, reduction='none') + .02*F.cross_entropy(routing, domain, reduction='none')
                    if distilled_teacher is not None:
                        with torch.no_grad():
                            neural = distilled_teacher(ids).float()
                        losses = losses + .5*(z-neural)**2
                    loss = losses.sum()/64
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                loss.backward(); running += float(loss.detach())
            if use_patterns:
                ix = rng.choice(len(kept['train']), 16, replace=False)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    z = model(pack([encoded['train'][i] for i in ix], 'cuda')).float()
                    y = torch.tensor([kept['train'][i]['label'] for i in ix], dtype=torch.float32, device='cuda')
                    loss = .1*F.binary_cross_entropy_with_logits(z, y)
                loss.backward(); running += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); opt.step()
            if (step+1) % 100 == 0:
                print('TRAIN', json.dumps(dict(arm=name, step=step+1, loss=running/(step+1), seconds=time.monotonic()-tic)), flush=True)
            if step+1 in freeze['average_steps']:
                path = folder/f'step-{step+1}.safetensors'; helpers.weights(model, path)
                history.append(dict(step=step+1, file=str(path), sha256=sha(path)))
                save(folder/'history.json', history)
        averaged = {}
        for entry in history:
            assert sha(Path(entry['file'])) == entry['sha256']
            state = load_file(entry['file'])
            for k,v in state.items():
                if k not in averaged: averaged[k] = v.double()
                else: averaged[k].add_(v.double())
        averaged = {k:(v/len(history)).float() for k,v in averaged.items()}
        path = a.out/(name+'-averaged.safetensors'); save_file(averaged, str(path)); model.load_state_dict(averaged)
        metrics = helpers.evaluate(model, c, 'cuda', 16384, a.out, name)
        probes = diagnostic(model, kept['heldout'], encoded['heldout'], a.out/(name+'-patterns.npz'))
        row = dict(name=name, experts=n_experts, patterns=use_patterns, file=str(path), weights_sha256=sha(path),
            validation=metrics, pattern_diagnostic=probes,
            passes_gate=all(metrics[d]['correct'] >= freeze['minimum_correct'][d] for d in ('imdb','sst')),
            seconds=time.monotonic()-tic, compressed_teacher=None if teacher_record is None else teacher_record['name'])
        candidates.append(row); save(a.out/'results.json', dict(candidates=candidates, test_accessed=False))
        print('CANDIDATE', json.dumps(row), flush=True)
        del model, opt, base, extra, averaged, state, distilled_teacher
    eligible = [r for r in candidates if r['passes_gate']]
    if eligible:
        best = min(eligible, key=lambda r: rank(r, teacher_metrics))
        save(a.out/'nomination.json', dict(selected=best, freeze_sha256=sha(a.out/'freeze.json'), selected_before_test=True))
        save(a.out/'training-complete.json', dict(status='nominated', seconds=time.monotonic()-start))
        print('NOMINATED', json.dumps(best), flush=True)
    else:
        save(a.out/'complete.json', dict(status='validation_gate_failed', test_accessed=False, seconds=time.monotonic()-start))
        print('STOP: no candidate passed both development gates; no official tests', flush=True)


if __name__ == '__main__':
    main()

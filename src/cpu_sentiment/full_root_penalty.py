"""Full-root, graph-matched sham/L2SP continuation; original test splits sealed.

Protocol publication and design are external prerequisites.  This module never
fetches a URL; verification consumes the independently downloaded local copy.
"""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from . import starting_point_regularization as sp
from . import phrase_symmetric_train as prior
from . import instance_transfer as h
from .data import sha256
from .kd_cache import digest, teacher_tokens
from .model import load_bundle
from .repr_model import distill_loss
from .scratch_data import key, SHARD
from .scratch_plus import hashes, tensor_batch
from .util import cpu, get_json, rss_mb, seed_all

ROOT = Path('/agent/workspace/recovery')
OUT = ROOT / 'fullroot-run-v1'
STUDY = Path(__file__).parents[2]
DESIGN = 'docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md'
SEEDS = (461, 467)
SOURCES = ('old', 'broad')
CONDITIONS = ('sham', 'l2sp')
ARMS = tuple(f'{s}-{c}-{seed}' for seed in SEEDS for s in SOURCES for c in CONDITIONS)
NROOTS, NPHRASES, ROOT_BATCH, PHRASE_BATCH = 6047, 756, 48, 32
STEPS, CHECKPOINTS, ALPHA = 126, (42, 84, 126), .01
BASE_COMMIT, BASE_ARCHIVE = sp.BASE_COMMIT, sp.BASE_ARCHIVE
BASE_TAR = 'l2sp-pr27-base/pr27.tar.gz'
PREVIOUS = ('lock.json', 'freeze.json', 'precommit.json', 'precommit.zip',
            'precommit-public.zip', 'precommit-proof.json', 'selection.json',
            'selection-lock.json', 'selection.zip', 'selection-public.zip', 'selection-proof.json')
METADATA = ('coverage-run/teacher-broad.json', 'coverage-run/feasibility.json',
            'coverage-run/amended-feasibility.json', 'coverage-run/reduced-feasibility.json',
            'phrase-run-v2/teacher.json')
DATA_FILES = {'sst/stsa.binary.train', 'sst/stsa.fine.train',
              'sst/stsa.binary.dev', 'sst/stsa.fine.dev', SHARD}
PROTOCOL_FIELDS = {
    'study': 'full-root-graph-matched-l2sp-v1', 'base_commit': BASE_COMMIT,
    'base_commit_provenance': 'user-supplied PR27 commit; no Git signature verification claimed',
    'base_archive_sha256': BASE_ARCHIVE, 'reference': 'all trainable seed201 parameters; unnormalized squared L2',
    'alpha': ALPHA, 'seeds': list(SEEDS), 'sources': list(SOURCES),
    'conditions': list(CONDITIONS), 'arms': list(ARMS), 'roots': NROOTS,
    'phrases': NPHRASES, 'roots_per_batch': ROOT_BATCH, 'phrases_per_batch': PHRASE_BATCH,
    'updates': STEPS, 'checkpoint_steps': list(CHECKPOINTS),
    'optimizer': {'name': 'AdamW', 'fused': True, 'learning_rate': .000065, 'weight_decay': .02, 'gradient_clip': 1.0},
    'primary': 'mean paired l2sp-minus-sham binary accuracy across four source/seed pairs',
    'bootstrap_replicates': 10000, 'original_test_opened': False,
    'post_prior_dev': True, 'independent_evaluation_nominee': 'unchanged seed201',
    'prior_freeze': sp.FREEZE, 'prior_lock': sp.OLD_LOCK,
}


def make_plan(seed, nroots=NROOTS, nphrases=NPHRASES):
    if seed not in SEEDS or nroots != NROOTS or nphrases != NPHRASES:
        raise ValueError('Unexpected plan dimensions or seed')
    rng = np.random.default_rng(seed)
    roots = rng.permutation(nroots).tolist()
    slots = []
    while len(slots) < STEPS * PHRASE_BATCH:
        slots.extend(rng.permutation(nphrases).tolist())
    slots = slots[:STEPS * PHRASE_BATCH]
    return [{'roots': roots[i * ROOT_BATCH:(i + 1) * ROOT_BATCH],
             'phrases': slots[i * PHRASE_BATCH:(i + 1) * PHRASE_BATCH]} for i in range(STEPS)]


def output_guard(a):
    out = Path(a.out)
    if (out != OUT or out.is_symlink() or ROOT.is_symlink() or ROOT.resolve() != ROOT
            or not out.is_dir() or sp.safe_path(ROOT, OUT.name) != out):
        raise ValueError('Unexpected output path')
    p = out / '.writer.lock'
    if p.is_symlink() or (p.exists() and not p.is_file()):
        raise ValueError('Unsafe writer lock')


def input_names():
    # Explicit union of every file read by prior.setup and its predecessor checks.
    names = set(sp.OLD_INPUTS) | set(METADATA) | {BASE_TAR}
    names.update('matched-run/' + n for n in PREVIOUS)
    return sorted(names)


def preflight(a):
    """Reject aliases, symlinks and unexpected data entries before file reads."""
    output_guard(a)
    expected = {'data': ROOT/'data', 'base': ROOT/'candidate', 'teacher': ROOT/'teacher',
                'tree_a': ROOT/'tree-data/tree-a.txt', 'tree_b': ROOT/'tree-data/tree-b.txt',
                'prior': STUDY/'configs/repr-prespecified.json',
                'config': STUDY/'configs/research-phrase-target-v1.json'}
    for name, want in expected.items():
        got = Path(getattr(a, name))
        if got != want or got.is_symlink() or got.resolve() != want:
            raise ValueError('Wrong or noncanonical input path: ' + name)
    # Exact inventory, including rejecting even the presence of sealed test inputs.
    prior.tree.exact_entries(a.data, DATA_FILES, {'sst'})
    prior.tree.exact_entries(a.base, set(prior.tree.BASE_HASHES))
    prior.tree.exact_entries(ROOT/'tree-data', {'tree-a.txt', 'tree-b.txt'})
    prior.tree.exact_entries(a.teacher, set(prior.cache.ASSETS))
    for name in input_names():
        p = sp.safe_path(ROOT, name)
        if not p.is_file():
            raise ValueError('Missing declared input: ' + name)
    for name in ('configs/repr-prespecified.json', 'configs/research-phrase-target-v1.json'):
        if not sp.safe_path(STUDY, name).is_file():
            raise ValueError('Missing config')
    prior.tree.validate_inputs(a.data, a.base, a.tree_a, a.tree_b, a.prior)


def source_manifest():
    files = list((STUDY/'src/cpu_sentiment').glob('*.py'))
    files += list((STUDY/'tests').glob('test_*.py'))
    files += list((STUDY/'configs').glob('*.json'))
    files += list(STUDY.glob('requirements*.txt'))
    files += [STUDY/'tests/conftest.py', STUDY/'pyproject.toml', STUDY/DESIGN,
              STUDY/'docs/research/SST_FULL_ROOT_L2SP_DESIGN.md',
              STUDY/'docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md',
              STUDY/'docs/research/SST_L2SP_RUNTIME.md',
              STUDY/'docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md']
    # Inherited precommit may name scripts and other documentation.
    files += [STUDY/n for n in sp.predecessor_manifest()['sources']]
    out = {}
    for p in sorted(set(files)):
        name = p.relative_to(STUDY).as_posix()
        checked = sp.safe_path(STUDY, name)
        if not checked.is_file():
            raise ValueError('Missing protocol source/design: ' + name)
        out[name] = sha256(checked)
    return out


def validate_config(cfg):
    required = {'seeds': list(SEEDS), 'epochs': 1, 'roots_per_batch': ROOT_BATCH,
                'phrases_per_batch': PHRASE_BATCH, 'learning_rate': .000065,
                'weight_decay': .02, 'gradient_clip': 1., 'bootstrap_replicates': 10000}
    if any(cfg.get(k) != v for k, v in required.items()):
        raise ValueError('Inherited configuration mismatch')


def validate_setup(result):
    cfg, coh, roots, internal, dev, data, rootdata, valid, targets, anchor, tok = result
    validate_config(cfg)
    if (set(coh) != set(SOURCES) or set(data) != set(SOURCES) or set(targets) != set(SOURCES)
            or len(roots) != NROOTS or len(rootdata) != NROOTS
            or any(len(coh[s]) != NPHRASES or len(data[s]) != NPHRASES or len(targets[s]) != NPHRASES for s in SOURCES)
            or len(anchor) != NROOTS):
        raise ValueError('Unexpected source, root or target lengths')
    prior.validate_slots(coh, {s: [x[0] for x in data[s]] for s in SOURCES})
    return result


def verify_prior(a):
    preflight(a)
    # Bound predecessor input list and source paths before inherited code reads them.
    sp.predecessor_manifest()
    if sha256(ROOT/'matched-run/freeze.json') != sp.FREEZE or sha256(ROOT/'matched-run/lock.json') != sp.OLD_LOCK:
        raise ValueError('Predecessor freeze or lock changed')
    if sha256(ROOT/BASE_TAR) != BASE_ARCHIVE:
        raise ValueError('PR27 archive identity changed')
    b = SimpleNamespace(**{**vars(a), 'out': ROOT/'matched-run'})
    return validate_setup(prior.setup(b))


def architecture(base):
    model, _, _ = load_bundle(base)
    ref = sp.parameter_reference(model)
    if not ref:
        raise ValueError('Empty model reference')
    desc = [{'name': n, 'shape': list(p.shape), 'dtype': str(p.dtype),
             'trainable': bool(p.requires_grad)} for n, p in model.named_parameters()]
    if len({v['name'] for v in desc}) != len(desc):
        raise ValueError('Duplicate parameter names')
    return {'parameters': desc, 'reference_sha256': prior.tree.BASE_HASHES['model.safetensors']}


def identity(a, setup):
    return {**PROTOCOL_FIELDS, 'source_manifest': source_manifest(),
            'inputs': {n: sha256(sp.safe_path(ROOT, n)) for n in input_names()},
            'runtime': sp.runtime(), 'config': setup[0], 'architecture': architecture(a.base),
            'plans': {str(seed): digest(make_plan(seed)) for seed in SEEDS}}


def protocol_inventory(out):
    # Check before opening the writer; preserve interrupted attempts.
    for p in out.iterdir():
        if p.is_symlink() or not (p.name in {'.writer.lock', 'protocol.json.tmp'}
                                  or re.fullmatch(r'protocol\.json\.interrupted-\d+', p.name)):
            raise ValueError('Unexpected existing output; preserve')


def protocol(a):
    protocol_inventory(a.out)
    setup = verify_prior(a)
    sp.safe_put_json(a.out/'protocol.json', identity(a, setup))
    print('protocol_sha256', sha256(a.out/'protocol.json'), flush=True)


def verify_protocol(a):
    preflight(a)  # data allowlist precedes even the protocol JSON read
    p = get_json(a.out/'protocol.json')
    proof = get_json(a.out/'protocol-proof.json')
    if (not proof.get('public_download_verified') or not prior.sym.valid_public_url(proof.get('share_url', ''))
            or proof.get('protocol_sha256') != sha256(a.out/'protocol.json')
            or proof.get('archive_sha256') != sha256(a.out/'protocol.zip')
            or proof.get('archive_sha256') != sha256(a.out/'protocol-public.zip')
            or (a.out/'protocol.zip').read_bytes() != (a.out/'protocol-public.zip').read_bytes()):
        raise ValueError('Public protocol proof mismatch')
    if set(p) != set(PROTOCOL_FIELDS) | {'source_manifest', 'inputs', 'runtime', 'config', 'architecture', 'plans'}:
        raise ValueError('Protocol fields changed')
    if any(p.get(k) != v for k, v in PROTOCOL_FIELDS.items()):
        raise ValueError('Protocol identity changed')
    if set(p.get('inputs', {})) != set(input_names()):
        raise ValueError('Protocol input inventory changed')
    # Compare source and inventory before opening anything named by the manifest.
    expected_sources = source_manifest()
    if p.get('source_manifest') != expected_sources or p.get('runtime') != sp.runtime():
        raise ValueError('Protocol source or runtime changed')
    with ZipFile(a.out/'protocol.zip') as z:
        members = z.namelist()
        expected = {'protocol.json'} | {'overlay/'+n for n in expected_sources}
        if len(members) != len(expected) or set(members) != expected or z.read('protocol.json') != (a.out/'protocol.json').read_bytes():
            raise ValueError('Protocol archive inventory mismatch')
        for name in expected_sources:
            if z.read('overlay/'+name) != sp.safe_path(STUDY, name).read_bytes():
                raise ValueError('Protocol archive source mismatch')
    if any(sha256(sp.safe_path(ROOT, n)) != p['inputs'][n] for n in input_names()):
        raise ValueError('Protocol input changed')
    setup = verify_prior(a)
    if p != identity(a, setup):
        raise ValueError('Protocol architecture, reference, plan or configuration changed')
    return setup


def _tree_safe(p):
    if p.is_symlink():
        raise ValueError('Symlink in output')
    if p.is_dir():
        for child in p.iterdir():
            _tree_safe(child)
    elif not p.is_file():
        raise ValueError('Unexpected output entry type')


def inventory(out, stage):
    allowed = {'.writer.lock', 'protocol.json', 'protocol.zip', 'protocol-public.zip',
               'protocol-proof.json', 'arms', 'freeze.json', 'dev-opened.json', 'dev', 'report.json'}
    for p in out.iterdir():
        if p.name not in allowed and not re.fullmatch(r'(protocol|freeze|dev-opened|report)\.json\.(tmp|interrupted-\d+)', p.name):
            raise ValueError('Unexpected study output')
        _tree_safe(p)
    if stage in ('fit', 'freeze') and any(p.name in {'dev', 'dev-opened.json', 'report.json'} or
            re.fullmatch(r'(dev-opened|report)\.json\.(tmp|interrupted-\d+)', p.name) for p in out.iterdir()):
        raise ValueError('Unexpected pre-freeze dev evidence')
    if stage == 'fit' and any(p.name == 'freeze.json' or re.fullmatch(r'freeze\.json\.(tmp|interrupted-\d+)', p.name) for p in out.iterdir()):
        raise ValueError('Freeze attempted; fitting blocked')
    if (out/'dev').exists() and not (out/'dev-opened.json').is_file():
        raise ValueError('Unbound dev directory')
    if any(p.name == 'report.json' or re.fullmatch(r'report\.json\.(tmp|interrupted-\d+)', p.name) for p in out.iterdir()) and not (out/'dev-opened.json').is_file():
        raise ValueError('Unbound report')
    folder = out/'arms'
    if folder.exists():
        if not folder.is_dir() or not {p.name for p in folder.iterdir()} <= set(ARMS):
            raise ValueError('Unknown arm')
        for d in folder.iterdir():
            if not d.is_dir():
                raise ValueError('Invalid arm directory')
            for p in d.iterdir():
                if p.name not in {'done.json', 'done.json.tmp', 'bundle', 'bundle.pending', 'checkpoints'} and not re.fullmatch(r'(bundle|done\.json)\.interrupted-\d+', p.name):
                    raise ValueError('Unexpected arm entry')
            bundle = d/'bundle'
            if bundle.exists() and (not bundle.is_dir() or {x.name for x in bundle.iterdir()} != {'model.json', 'model.safetensors', 'vocab.txt'}):
                raise ValueError('Unexpected bundle inventory')
            cp = d/'checkpoints'
            if cp.exists():
                if not cp.is_dir():
                    raise ValueError('Invalid checkpoint directory')
                for item in cp.iterdir():
                    if not item.is_dir() or not re.fullmatch(r'step-(0042|0084|0126)(\.pending|\.interrupted-\d+)?', item.name):
                        raise ValueError('Unexpected checkpoint entry')
                    if item.name in {'step-0042', 'step-0084', 'step-0126'} and {x.name for x in item.iterdir()} != {'state.pt', 'checkpoint.json'}:
                        raise ValueError('Unexpected completed checkpoint contents')
    dev = out/'dev'
    if dev.exists():
        if not dev.is_dir():
            raise ValueError('Invalid dev directory')
        for p in dev.iterdir():
            if not p.is_dir() or not any(p.name in (n, n+'.pending') or re.fullmatch(re.escape(n)+r'\.interrupted-\d+', p.name) for n in ARMS):
                raise ValueError('Unexpected dev entry')
            if p.name in ARMS and {x.name for x in p.iterdir()} != {'prediction.json', 'sha256.txt'}:
                raise ValueError('Unexpected prediction cache contents')


def finite_number(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate_diagnostics(state, step):
    trace, norms, sums = state.get('rng_trace'), state.get('grad_norms'), state.get('sums')
    if (not isinstance(trace, list) or len(trace) != step or any(not isinstance(x, str) or not re.fullmatch(r'[0-9a-f]{64}', x) for x in trace)
            or not isinstance(norms, list) or len(norms) != step or any(not finite_number(x) or x < 0 for x in norms)
            or not isinstance(sums, list) or len(sums) != 5 or any(not finite_number(x) for x in sums)
            or not finite_number(state.get('seconds')) or state['seconds'] < 0
            or not finite_number(state.get('cpu_seconds')) or state['cpu_seconds'] < 0):
        raise ValueError('Invalid checkpoint diagnostics')
    if not isinstance(state.get('rng'), torch.Tensor) or not isinstance(state.get('model'), dict) or not isinstance(state.get('optimizer'), dict):
        raise ValueError('Incomplete checkpoint state')
    try:torch.Generator(device='cpu').set_state(state['rng'])
    except (RuntimeError,TypeError) as exc:raise ValueError('Invalid checkpoint RNG state') from exc


def validate_optimizer(state,model,expected_step=None):
    if not isinstance(state,dict) or not isinstance(state.get('param_groups'),list) or len(state['param_groups'])!=1 or not isinstance(state.get('state'),dict):
        raise ValueError('Invalid optimizer state structure')
    group=state['param_groups'][0]
    expected={'lr':.000065,'weight_decay':.02,'betas':(.9,.999),'eps':1e-8,'amsgrad':False,'foreach':None,
              'maximize':False,'capturable':False,'differentiable':False,'fused':True}
    if any(group.get(k)!=v for k,v in expected.items()):raise ValueError('Optimizer hyperparameters differ from protocol')
    params=[p for p in model.parameters() if p.requires_grad];ids=group.get('params')
    if not isinstance(ids,list) or len(ids)!=len(params) or len(set(ids))!=len(ids) or not set(state['state'])<=set(ids):raise ValueError('Optimizer parameter identity mismatch')
    if expected_step is not None and expected_step>0 and set(state['state'])!=set(ids):raise ValueError('Missing optimizer moments at nonzero step')
    for idx,param in zip(ids,params):
        v=state['state'].get(idx,{})
        if not isinstance(v,dict):raise ValueError('Invalid optimizer slot')
        if expected_step is not None and expected_step>0 and not v:raise ValueError('Empty optimizer moments at nonzero step')
        if v:
            if set(v)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('Unexpected optimizer slots')
            if not isinstance(v['step'],torch.Tensor) or v['step'].numel()!=1 or not torch.isfinite(v['step']).all() or v['step'].item()<0:raise ValueError('Invalid optimizer step')
            if expected_step is not None and v['step'].item()!=expected_step:raise ValueError('Optimizer step counter mismatch')
            for k in ('exp_avg','exp_avg_sq'):
                x=v[k]
                if not isinstance(x,torch.Tensor) or x.shape!=param.shape or x.dtype!=param.dtype or not torch.isfinite(x).all():raise ValueError('Invalid optimizer moment')


def objective(root, gold, teacher, reg, cfg, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition')
    task = root + cfg['phrase_weight'] * (1.0*gold + 0.0*teacher)
    total = task + (0.0 if condition == 'sham' else 1.0) * reg
    if not all(bool(torch.isfinite(v).all()) for v in (root, gold, teacher, reg, task, total)):
        raise ValueError('Nonfinite loss component')
    return total, task


def validate_existing_history(d,arm,seed,lh,ph,model,latest_state):
    latest=latest_state['next_batch']
    if latest not in CHECKPOINTS:raise ValueError('Invalid latest checkpoint step')
    required=[step for step in CHECKPOINTS if step<=latest]
    observed={}
    for step in required:
        folder=d/'checkpoints'/f'step-{step:04d}';p=folder/'state.pt';meta_path=folder/'checkpoint.json'
        if not p.is_file() or not meta_path.is_file():raise ValueError('Missing required checkpoint history')
        meta=get_json(meta_path)
        if sha256(p)!=meta.get('sha256'):raise ValueError('Checkpoint history payload mismatch')
        state=torch.load(p,map_location='cpu',weights_only=True)
        h.checkpoint_identity(state,arm,seed,lh,ph,STEPS);validate_diagnostics(state,step);validate_optimizer(state['optimizer'],model,expected_step=step)
        expected=model.state_dict()
        if set(state['model'])!=set(expected):raise ValueError('Checkpoint model key mismatch')
        for k,v in state['model'].items():
            if not isinstance(v,torch.Tensor) or v.shape!=expected[k].shape or v.dtype!=expected[k].dtype or (v.is_floating_point() and not torch.isfinite(v).all()):raise ValueError('Checkpoint model tensor mismatch: '+k)
        if state['next_batch']!=step or any(meta.get(k)!=state.get(k) for k in ('arm','seed','lock_sha256','plan_sha256','total_updates','next_batch')):
            raise ValueError('Checkpoint history identity mismatch')
        if state['rng_trace']!=latest_state['rng_trace'][:step] or state['grad_norms']!=latest_state['grad_norms'][:step]:raise ValueError('Checkpoint history trace mismatch')
        observed[str(step)]=meta['sha256']
    return observed


def validate_checkpoint_history(d,arm,seed,lh,ph,model,final_state):
    if final_state.get('next_batch')!=STEPS:raise ValueError('Final checkpoint is incomplete')
    return validate_existing_history(d,arm,seed,lh,ph,model,final_state)


def validate_done(d, arm, seed, lh, ph):
    r = prior.validate_done(d, arm, seed, lh, ph, STEPS)
    state, checkpoint_hash = h.load_latest_checkpoint(d/'checkpoints', arm, seed, lh, ph, STEPS)
    validate_diagnostics(state, STEPS)
    if (r.get('loss_component_names') != ['task', 'root', 'gold', 'teacher', 'penalty']
            or r.get('loss_components') != [v/STEPS for v in state['sums']]
            or r.get('grad_norms') != state['grad_norms']
            or r.get('gradient_clipped_steps') != sum(v > 1. for v in state['grad_norms'])
            or not finite_number(r.get('final_penalty')) or r['final_penalty'] < 0
            or not finite_number(r.get('final_reference_l2')) or r['final_reference_l2'] < 0
            or not math.isclose(r['final_reference_l2']**2, 2*r['final_penalty']/ALPHA, rel_tol=1e-5, abs_tol=1e-8)
            or not finite_number(r.get('seconds')) or r['seconds'] < state['seconds']
            or not finite_number(r.get('cpu_seconds')) or r['cpu_seconds'] < state['cpu_seconds']
            or r.get('cost_scope')!='checkpointed per-arm time; excludes shared setup and uncheckpointed work lost on interruption'
            or not finite_number(r.get('peak_process_rss_mib')) or r['peak_process_rss_mib'] <= 0
            or r.get('checkpoint_sha256') != checkpoint_hash):
        raise ValueError('Completed diagnostics mismatch')
    # Bind the checkpoint's full model state to the installed bundle and
    # independently recompute its distance from the pinned starting point.
    from safetensors.torch import load_file
    saved = load_file(str(d/'bundle/model.safetensors'))
    if set(saved) != set(state['model']) or any(not torch.equal(saved[k], state['model'][k].cpu()) for k in saved):
        raise ValueError('Completed bundle/checkpoint mismatch')
    model, _, base_meta = load_bundle(ROOT/'candidate')
    validate_optimizer(state['optimizer'],model,expected_step=STEPS)
    if r.get('checkpoint_sha256s')!=validate_checkpoint_history(d,arm,seed,lh,ph,model,state):raise ValueError('Completed checkpoint history changed')
    expected_meta = dict(base_meta, research=dict(stage='full-root graph-matched starting-point penalty', arm=arm,
        seed=seed, alpha=ALPHA, reference_sha256=prior.tree.BASE_HASHES['model.safetensors'],
        lineage='seed201 student; inherited pretrained teacher supervision and WordPiece'))
    if get_json(d/'bundle/model.json') != expected_meta or sha256(d/'bundle/vocab.txt') != sha256(ROOT/'candidate/vocab.txt'):
        raise ValueError('Completed bundle configuration or vocabulary changed')
    reference = sp.parameter_reference(model)
    model.load_state_dict(state['model'], strict=True)
    penalty = float(sp.starting_point_penalty(model, reference, ALPHA).detach())
    if not math.isclose(penalty, r['final_penalty'], rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError('Completed reference penalty mismatch')
    return r


def restore_checkpoint(model,opt,cp,arm,seed,lh,ph):
    state,_=h.load_latest_checkpoint(cp,arm,seed,lh,ph,STEPS)
    if state is None:return None
    start=state['next_batch']
    if start not in CHECKPOINTS:raise ValueError('Invalid resume step')
    validate_diagnostics(state,start);validate_optimizer(state['optimizer'],model,expected_step=start)
    validate_existing_history(cp.parent,arm,seed,lh,ph,model,state)
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);validate_optimizer(opt.state_dict(),model,expected_step=start)
    torch.random.set_rng_state(state['rng'])
    return state


def fit(a):
    h.ensure_fit_allowed(a.out)
    inventory(a.out, 'fit')
    cfg, coh, roots, internal, devrows, data, rootdata, valid, targets, anchor, tok = verify_protocol(a)
    lh = sha256(a.out/'protocol.json')
    for seed in SEEDS:
        steps = make_plan(seed); ph = digest(steps)
        for source in SOURCES:
            for condition in CONDITIONS:
                arm = f'{source}-{condition}'; name = f'{arm}-{seed}'
                d = a.out/'arms'/name; d.mkdir(parents=True, exist_ok=True)
                cp = d/'checkpoints'
                if (d/'done.json').exists():
                    validate_done(d, arm, seed, lh, ph)
                    continue
                seed_all(seed)
                model, _, meta = load_bundle(a.base)
                reference = sp.parameter_reference(model)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=.000065, weight_decay=.02, fused=True)
                start, spent, cpu_spent, sums, trace, norms = 0, 0., 0., [0.]*5, [], []
                state=restore_checkpoint(model,opt,cp,arm,seed,lh,ph)
                if state is not None:
                    start = state['next_batch']
                    spent, cpu_spent, sums, trace, norms = state['seconds'], state['cpu_seconds'], state['sums'], state['rng_trace'], state['grad_norms']
                print('start',name,'resume_step',start,'total_updates',STEPS,flush=True)
                t0 = time.monotonic(); cpu0 = time.process_time()
                for j in range(start, STEPS):
                    pi, ri = steps[j]['phrases'], steps[j]['roots']
                    items = [data[source][k] for k in pi] + [rootdata[k] for k in ri]
                    x, mask, y = tensor_batch(items, list(range(len(items))))
                    opt.zero_grad(set_to_none=True)
                    trace.append(prior.rng_hash(torch.random.get_rng_state()))
                    z = model(x, mask); pz, rz = z[:len(pi)], z[len(pi):]
                    py, ry = y[:len(pi)], y[len(pi):]
                    hard = F.cross_entropy(rz, ry, label_smoothing=cfg['label_smoothing'])
                    kl = distill_loss(rz, anchor[ri], cfg)
                    root = (1-cfg['anchor_weight'])*hard + cfg['anchor_weight']*kl
                    gold, teacher = prior.old.target_losses(pz, py, targets[source][pi], cfg)
                    reg = sp.starting_point_penalty(model, reference, alpha=ALPHA)
                    loss, task = objective(root, gold, teacher, reg, cfg, condition)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not bool(torch.isfinite(norm)):
                        raise ValueError('Nonfinite gradient')
                    norms.append(float(norm.detach())); opt.step()
                    for k, v in enumerate((task, root, gold, teacher, reg)):
                        sums[k] += float(v.detach())
                    if j+1 in CHECKPOINTS:
                        sp.write_checkpoint(cp, dict(arm=arm, seed=seed, lock_sha256=lh, plan_sha256=ph,
                            total_updates=STEPS, next_batch=j+1, model=model.state_dict(), optimizer=opt.state_dict(),
                            rng=torch.random.get_rng_state(), rng_trace=trace, grad_norms=norms,
                            seconds=spent+time.monotonic()-t0, cpu_seconds=cpu_spent+time.process_time()-cpu0, sums=sums))
                        print('checkpoint',name,j+1,'/',STEPS,'wall_seconds',round(spent+time.monotonic()-t0,1),
                              'cpu_seconds',round(cpu_spent+time.process_time()-cpu0,1),flush=True)
                final_reg = float(sp.starting_point_penalty(model, reference, alpha=ALPHA).detach())
                meta = dict(meta, research=dict(stage='full-root graph-matched starting-point penalty', arm=arm,
                    seed=seed, alpha=ALPHA, reference_sha256=prior.tree.BASE_HASHES['model.safetensors'],
                    lineage='seed201 student; inherited pretrained teacher supervision and WordPiece'))
                sp.install_bundle(d, model, a.base, meta, start, STEPS)
                state, ch = h.load_latest_checkpoint(cp, arm, seed, lh, ph, STEPS)
                if state is None or state['next_batch'] != STEPS:
                    raise ValueError('Missing final checkpoint')
                validate_diagnostics(state, STEPS)
                checkpoint_sha256s=validate_checkpoint_history(d,arm,seed,lh,ph,model,state)
                sp.safe_put_json(d/'done.json', dict(arm=arm, seed=seed, lock_sha256=lh, plan_sha256=ph,
                    updates=STEPS, checkpoint_sha256=ch, checkpoint_sha256s=checkpoint_sha256s, rng_trace=trace,
                    post_update_rng_sha256=prior.rng_hash(state['rng']),
                    loss_component_names=['task', 'root', 'gold', 'teacher', 'penalty'],
                    loss_components=[x/STEPS for x in sums], grad_norms=norms,
                    gradient_clipped_steps=sum(x > 1.0 for x in norms), final_penalty=final_reg,
                    final_reference_l2=(2*final_reg/ALPHA)**.5,
                    seconds=spent+time.monotonic()-t0, cpu_seconds=cpu_spent+time.process_time()-cpu0,
                    cost_scope='checkpointed per-arm time; excludes shared setup and uncheckpointed work lost on interruption',
                    peak_process_rss_mib=rss_mb(), bundle_sha256=hashes(d/'bundle')))
                print('complete',name,'final_penalty',round(final_reg,8),'wall_seconds',round(spent+time.monotonic()-t0,1),flush=True)


def frozen_records(out, f, lh):
    records = f.get('arms')
    if (f.get('protocol_sha256') != lh or not isinstance(records, list) or len(records) != len(ARMS)
            or {f"{r.get('arm')}-{r.get('seed')}" for r in records} != set(ARMS)):
        raise ValueError('Freeze mismatch or duplicate records')
    by_name = {}
    for r in records:
        name = f"{r['arm']}-{r['seed']}"
        got = validate_done(out/'arms'/name, r['arm'], r['seed'], lh, digest(make_plan(r['seed'])))
        if got != r:
            raise ValueError('Frozen record changed')
        by_name[name] = r
    for seed in SEEDS:
        for source in SOURCES:
            prior.validate_pair([by_name[f'{source}-sham-{seed}'], by_name[f'{source}-l2sp-{seed}']])
    return by_name


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():
        raise ValueError('Already frozen or scored')
    inventory(a.out, 'freeze'); verify_protocol(a)
    lh = sha256(a.out/'protocol.json')
    folder = a.out/'arms'
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != set(ARMS):
        raise ValueError('Wrong arm inventory')
    records = []
    for name in ARMS:
        arm, seed = name.rsplit('-', 1); seed = int(seed)
        records.append(validate_done(folder/name, arm, seed, lh, digest(make_plan(seed))))
    f = dict(protocol_sha256=lh, arms=records, prior_freeze=sp.FREEZE,
             primary=PROTOCOL_FIELDS['primary'], independent_evaluation_nominee='unchanged seed201',
             post_prior_dev=True, original_test_opened=False)
    frozen_records(a.out, f, lh)
    sp.safe_put_json(a.out/'freeze.json', f)


def dev(a):
    if not (a.out/'freeze.json').is_file():
        raise ValueError('Freeze required before dev scoring')
    inventory(a.out, 'dev')
    cfg, coh, roots, internal, rows, data, rootdata, valid, targets, anchor, tok = verify_protocol(a)
    f = get_json(a.out/'freeze.json'); lh = sha256(a.out/'protocol.json'); fh = sha256(a.out/'freeze.json')
    if (f.get('prior_freeze') != sp.FREEZE or f.get('primary') != PROTOCOL_FIELDS['primary']
            or f.get('independent_evaluation_nominee') != 'unchanged seed201'
            or f.get('post_prior_dev') is not True or f.get('original_test_opened') is not False):
        raise ValueError('Freeze metadata mismatch')
    recs = frozen_records(a.out, f, lh)
    dh = h.row_digest(rows)
    marker = dict(freeze_sha256=fh, dev_rows_sha256=dh, split='original repeatedly reused SST dev', original_test_opened=False)
    mp = a.out/'dev-opened.json'
    if mp.exists():
        if get_json(mp) != marker:
            raise ValueError('Dev marker changed')
    else:
        sp.safe_put_json(mp, marker)
    samples = list(zip(teacher_tokens(tok, rows, 64), [r.label for r in rows]))
    gold = np.array([r.label for r in rows]); vals = {}
    for name in ARMS:
        vals[name] = sp.treatment_prediction(a, recs[name], samples, dh)
        sp.validate_prediction_metrics(vals[name], gold)
    groups = {v: i for i, v in enumerate(sorted({key(r.text) for r in rows}))}
    gid = np.array([groups[key(r.text)] for r in rows]); ng = len(groups)
    if not ng:
        raise ValueError('Empty dev groups')
    pairs, diffs = [], []
    for seed in SEEDS:
        for source in SOURCES:
            t = np.array(vals[f'{source}-l2sp-{seed}']['predictions']) == gold
            c = np.array(vals[f'{source}-sham-{seed}']['predictions']) == gold
            delta = t.astype(float)-c.astype(float); diffs.append(delta)
            pairs.append(dict(source=source, seed=seed, l2sp_minus_sham=float(delta.mean()),
                              corrected=int((delta > 0).sum()), newly_wrong=int((delta < 0).sum())))
    mean = np.mean(np.stack(diffs), axis=0)
    sums = np.bincount(gid, weights=mean, minlength=ng); counts = np.bincount(gid, minlength=ng)
    rng = np.random.default_rng(cfg['bootstrap_seed']); boot = []
    for _ in range(10000):
        ix = rng.integers(0, ng, size=ng); boot.append(sums[ix].sum()/counts[ix].sum())
    report = dict(freeze_sha256=fh, split=marker['split'], primary=PROTOCOL_FIELDS['primary'],
        results={k: {x: y for x, y in v.items() if x != 'predictions'} for k, v in vals.items()},
        paired=pairs, primary_mean_l2sp_minus_sham=float(mean.mean()),
        paired_group_bootstrap_95=np.quantile(boot, [.025, .975]).tolist(),
        caveat='Adaptive reused dev; four correlated pairs share one seed201 starting model; not independent validation.',
        original_test_opened=False, independent_evaluation_nominee='unchanged seed201')
    if not all(finite_number(v) for v in [report['primary_mean_l2sp_minus_sham'], *report['paired_group_bootstrap_95']]):
        raise ValueError('Nonfinite report metric')
    path = a.out/'report.json'
    if path.exists():
        if get_json(path) != report:
            raise ValueError('Existing report differs')
    else:
        sp.safe_put_json(path, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['protocol', 'fit', 'freeze', 'dev'])
    for n in ('data', 'base', 'tree-a', 'tree-b', 'out', 'prior', 'teacher', 'config'):
        p.add_argument('--'+n, type=Path, required=True)
    a = p.parse_args(); cpu(1); output_guard(a)
    if a.stage == 'protocol':protocol_inventory(a.out)
    else:inventory(a.out, a.stage)
    with h.writer(a.out):
        {'protocol': protocol, 'fit': fit, 'freeze': freeze, 'dev': dev}[a.stage](a)


if __name__ == '__main__':
    main()

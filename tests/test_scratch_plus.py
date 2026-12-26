"""Offline tests: all text is synthetic, no model or dataset downloads."""
from pathlib import Path

import pytest
import torch

from cpu_sentiment import scratch_data
from cpu_sentiment.data import Row, sha256
from cpu_sentiment.model import (ScratchEncoder, ScratchPlusEncoder, batchize, load_bundle,
                                 logits, save_bundle, tokenize)
from cpu_sentiment.scratch_plus import KIND, encode, fit_vocab_rows
from cpu_sentiment.util import seed_all


def row(i, text, label=1):
    return Row(str(i), text, label)


def test_fetch_plan_only_train_and_original_dev(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(scratch_data, 'fetch_files', lambda p,u,h: calls.append((p,u,h)))
    scratch_data.prepare(tmp_path)
    assert set(calls[0][2]) == {f'stsa.{form}.{split}' for form in ('binary','fine')
                                for split in ('train','dev')}
    assert calls[1][2] == {scratch_data.SHARD: scratch_data.SHARD_SHA}
    assert scratch_data.REV in calls[1][1]
    heldout = tmp_path/'validation-00000-of-00001.parquet'
    heldout.write_bytes(b'not parquet')
    with pytest.raises(ValueError, match='official SST-2 training shard'):
        scratch_data.read_phrases(heldout)
    unexpected = tmp_path/scratch_data.SHARD
    unexpected.write_bytes(b'bad hash')
    with pytest.raises(ValueError, match='official SST-2 training shard'):
        scratch_data.read_phrases(unexpected)


def test_dev_text_exclusion_and_conflicts_are_row_accounted():
    original = [row(1,'Root Film'),row(2,'root film'),row(3,'Rival'),row(4,'DEV ’ s film .')]
    phrases = [row(5,'root FILM'),row(6,'rival',0),row(7,'phrase'),row(8,'phrase'),row(9,"dev's film.")]
    roots, expanded, audit = scratch_data.merge(original,phrases,["Dev's   film."])
    assert [r.id for r in roots]==['1','3']  # a phrase label must not change the root-only control
    assert [r.id for r in expanded]==['1','7']
    assert [audit[k] for k in ('dev_overlap_root_rows','dev_overlap_phrase_rows','dev_overlap_keys',
                                'conflict_groups','conflict_rows','duplicate_rows_removed')]==[1,1,1,1,2,3]
    assert sum(audit[k] for k in ('dev_overlap_root_rows','dev_overlap_phrase_rows','conflict_rows',
                                  'duplicate_rows_removed')) + len(expanded) == len(original)+len(phrases)


def test_tokenizer_does_not_learn_dev_or_held_out_words():
    cfg = {'vocab_cap':6}
    roots = [row(1,'root recurring recurring')]
    phrases = [row(2,'another phrase')]
    dev = [row(3,'SECRETDEV')]
    roots, expanded, _ = scratch_data.merge(roots,phrases,[r.text for r in dev])
    rt, ex = fit_vocab_rows(roots,cfg), fit_vocab_rows(expanded,cfg)
    assert 'another' not in rt and 'another' in ex
    assert 'secretdev' not in ex and encode(dev,ex,48)==[([1],1)]
    assert tokenize(['root ' * 100],KIND,rt,48)==[[rt['root']]*48]


def model_setup():
    arch = dict(vocab_size=8,max_len=12,dropout=.2,width=16,layers=2,heads=4,pool='mean_max',
                embedding_std=.04,position_std=.012)
    seed_all(17)
    return ScratchPlusEncoder(**arch), arch


def test_attention_gradients_and_masked_pooling():
    model, _ = model_setup()
    xs, mask = batchize([[2,3], [4,6,5,7]])
    model.eval()
    with torch.inference_mode():
        target = logits(model,KIND,xs,mask)
        changed = xs.clone()
        changed[~mask] = 7
        torch.testing.assert_close(logits(model,KIND,changed,mask),target)
        singleton = batchize([[2,3]])
        torch.testing.assert_close(logits(model,KIND,*singleton),target[0:1],atol=1e-6,rtol=1e-6)
    model.train()
    logits(model,KIND,xs,mask).square().mean().backward()
    assert all(b.self_attn.in_proj_weight.grad is not None and b.self_attn.in_proj_weight.grad.abs().sum()>0
               for b in model.blocks)


@pytest.mark.parametrize('kind',['scratch','scratch_plus_v1'])
def test_deterministic_bundle_roundtrip(tmp_path, kind):
    a, arch = model_setup()
    b, _ = model_setup()
    if kind=='scratch':
        arch = {k:arch[k] for k in ('vocab_size','max_len','dropout','width','layers','heads')}
        seed_all(29)
        a = ScratchEncoder(**arch)
        seed_all(29)
        b = ScratchEncoder(**arch)
    vocab = {'small': 2, 'film': 3}
    meta = {'kind':kind,'arch':arch,'max_len':12}
    save_bundle(tmp_path/'one',a,vocab,meta)
    save_bundle(tmp_path/'two',b,vocab,meta)
    assert sha256(tmp_path/'one'/'model.safetensors') == sha256(tmp_path/'two'/'model.safetensors')
    reload, tok, saved = load_bundle(tmp_path/'one')
    assert tok==vocab and saved==meta
    ids,mask=batchize([[2,3],[3]])
    torch.testing.assert_close(logits(a.eval(),kind,ids,mask),logits(reload,kind,ids,mask),rtol=0,atol=0)


def test_resume_replays_next_epoch_exactly(tmp_path, monkeypatch):
    import time
    import cpu_sentiment.scratch_plus as study

    torch.set_num_threads(1)
    model, arch = model_setup()
    cfg = {'batch':2,'optimizer':{'warmup_fraction':.08,'min_lr_ratio':.12,'weight_decay':.04}}
    vocab = {'small':2,'film':3,'slow':4,'liked':5}
    data = [([2,3],1),([2,4],0),([4],0),([5],1)]
    meta = {'kind':KIND,'arch':arch,'max_len':12}
    deadline = time.monotonic()+60
    def run(out, model, resume=False):
        return study.run_phase('synthetic',out,model,meta,vocab,data,data,cfg,17,deadline,
                               2,.002,.04,4,2,resume)
    full = run(tmp_path/'uninterrupted',model)
    seed_fn = study.seed_all
    def interrupt(seed):
        if seed == 17002:
            raise TimeoutError('synthetic interruption')
        return seed_fn(seed)
    monkeypatch.setattr(study,'seed_all',interrupt)
    restart_model, _ = model_setup()
    with pytest.raises(TimeoutError,match='synthetic interruption'):
        run(tmp_path/'restart',restart_model)
    monkeypatch.setattr(study,'seed_all',seed_fn)
    resumed = run(tmp_path/'restart',restart_model,resume=True)
    assert full['dev']==resumed['dev']
    assert sha256(Path(full['bundle'])/'model.safetensors')==sha256(Path(resumed['bundle'])/'model.safetensors')
    for x, y in zip(model.parameters(),restart_model.parameters()):
        torch.testing.assert_close(x,y,atol=0,rtol=0)

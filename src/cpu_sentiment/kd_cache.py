"""Pinned CPU teacher and resumable, identity-bound training logits."""
import hashlib
import json
from pathlib import Path
import time

import torch
from safetensors.torch import load_file, save_file

from .data import fetch_files, sha256
from .model import LABELS
from .util import get_json, put_json

TEACHER = 'distilbert/distilbert-base-uncased-finetuned-sst-2-english'
REVISION = '714eb0fa89d2f80546fda750413ed43d93601a13'
ASSETS = {
    'config.json': '582122c8f414793d131e10022ce9ba04e3811a9da6389137ee2f18665b4f4d15',
    'tokenizer_config.json': '5ab9097b4149371c5fd52b2d6e26cb6f9c07c0d19fcfdda895b1adad6b57c3e0',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
    'model.safetensors': '7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa',
    'README.md': '75f17282923fea5b541df92640e2d8646c4ff5e8e3e16ed0a7e4e50ee7588851',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def prepare_teacher(folder):
    fetch_files(folder, f'https://huggingface.co/{TEACHER}/resolve/{REVISION}/', ASSETS)


def verify_assets(folder):
    if any(sha256(folder / n) != h for n, h in ASSETS.items()):
        raise ValueError('Teacher asset hash mismatch')


def verify_labels(id2label, label2id):
    if ({i: str(v).lower() for i, v in id2label.items()} != dict(enumerate(LABELS))
            or {str(k).lower(): v for k, v in label2id.items()} != {k: i for i, k in enumerate(LABELS)}):
        raise ValueError('Teacher class order mismatch')


def load_teacher(folder):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    verify_assets(folder)
    tok = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True, trust_remote_code=False)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        output_loading_info=True, attn_implementation='sdpa')
    if any(info.values()):
        raise ValueError(f'Teacher did not load exactly: {info}')
    verify_labels(model.config.id2label, model.config.label2id)
    return model.cpu().eval().requires_grad_(False), tok


def token_spec(tok, max_len):
    import tokenizers
    import transformers
    return dict(backend_sha256=digest(json.loads(tok.backend_tokenizer.to_str())),
                max_length=max_len, truncation=True, padding='dynamic-right',
                tokenizers=tokenizers.__version__, transformers=transformers.__version__)


def teacher_tokens(tok, rows, max_len):
    if tok.padding_side != 'right':
        raise ValueError('Expected right padding')
    return tok([r.text for r in rows], truncation=True, max_length=max_len, padding=False,
               return_attention_mask=False)['input_ids']


def identity(rows, spec):
    entries = []
    for r in rows:
        if not r.id.startswith(('train:', 'glue-train:')) or r.label not in (0, 1):
            raise ValueError('KD cache accepts only training rows')
        entries.append([r.id, hashlib.sha256(r.text.encode()).hexdigest(), r.label])
    if len({r[0] for r in entries}) != len(entries):
        raise ValueError('Duplicate training ID')
    return dict(version=1, split='train', teacher=TEACHER, revision=REVISION,
                assets=ASSETS, labels=list(LABELS), tokenization=spec,
                tokenization_sha256=digest(spec), rows=entries)


@torch.inference_mode()
def predict(model, tok, seq, batch, deadline=float('inf')):
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    result = torch.empty((len(seq), 2), dtype=torch.float32)
    for i in range(0, len(order), batch):
        if time.monotonic() >= deadline:
            raise TimeoutError('Teacher CPU budget reached')
        ix = order[i:i+batch]
        padded = tok.pad({'input_ids': [seq[j] for j in ix]}, return_tensors='pt')
        result[ix] = model(**padded).logits.float()
    if not torch.isfinite(result).all():
        raise ValueError('Non-finite teacher logits')
    return result


def verify_chunk(folder, chunk, n):
    path = folder / chunk['file']
    if sha256(path) != chunk['sha256']:
        raise ValueError('Cache logits hash mismatch')
    values = load_file(str(path), device='cpu')
    logits = values['logits']
    if set(values) != {'logits'} or logits.dtype != torch.float32 or logits.shape != (n, 2) or not torch.isfinite(logits).all():
        raise ValueError('Invalid cache chunk')
    return logits


def cache(folder, binding, seq=None, scorer=None, chunk_size=4096):
    """Read an exact manifest, or compute missing atomic shards. No dev/test cache path."""
    path = folder / 'manifest.json'
    n = len(binding['rows'])
    if not n or (seq is not None and len(seq) != n):
        raise ValueError('Unexpected training cache size')
    state = dict(binding=binding, chunk_size=chunk_size, chunks=[])
    if path.exists():
        state = get_json(path)
        if state['binding'] != binding or state['chunk_size'] != chunk_size:
            raise ValueError('Training cache identity mismatch (order, text, labels, or teacher)')
    elif scorer is None:
        raise ValueError('No training cache')
    spans = list(range(0, n, chunk_size))
    if len(state['chunks']) > len(spans):
        raise ValueError('Unexpected extra cache chunks')
    parts = []
    for i, start in enumerate(spans):
        end = min(start+chunk_size, n)
        file = f'train-{i:05d}.safetensors'
        fields = dict(start=start, end=end, file=file, rows_sha256=digest(binding['rows'][start:end]))
        if i < len(state['chunks']):
            record = state['chunks'][i]
            if any(record.get(k) != v for k, v in fields.items()):
                raise ValueError('Chunk alignment mismatch')
        else:
            if scorer is None or seq is None:
                raise ValueError('Incomplete training cache')
            start_time = time.monotonic()
            logits = scorer(seq[start:end])
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / (file + '.tmp')
            save_file({'logits': logits.contiguous()}, str(tmp))
            tmp.replace(folder / file)
            record = dict(fields, sha256=sha256(folder/file), seconds=time.monotonic()-start_time)
            verify_chunk(folder, record, end-start)
            state['chunks'].append(record)
            put_json(path, state)
            print(f'teacher train {end}/{n} ({record["seconds"]:.2f}s)', flush=True)
        parts.append(verify_chunk(folder, record, end-start))
    return torch.cat(parts)

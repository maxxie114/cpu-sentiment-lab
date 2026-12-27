"""CPU models, tokenization, and pickle-free inference bundles."""
from collections import Counter
import os
import re
import unicodedata

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from .util import get_json, put_json

PAD, UNK = 0, 1
LABELS = ('negative', 'positive')


def words(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", unicodedata.normalize('NFKC', text).casefold())


def fit_vocab(texts, cap):
    counts = Counter(token for text in texts for token in words(text))
    ranked = sorted(counts, key=lambda x: (-counts[x], x))
    return {token: idx for idx, token in enumerate(ranked[:cap-2], start=2)}


def tokenize(texts, kind, tokenizer, max_len):
    if kind in ('scratch', 'scratch_plus_v1'):
        return [[tokenizer.get(t, UNK) for t in words(x)[:max_len]] or [UNK] for x in texts]
    return tokenizer(list(texts), truncation=True, max_length=max_len, padding=False)['input_ids']


def batchize(sequences):
    width = max(map(len, sequences))
    ids = torch.tensor([row + [PAD] * (width - len(row)) for row in sequences], device='cpu')
    mask = torch.tensor([[True] * len(row) + [False] * (width - len(row)) for row in sequences], device='cpu')
    return ids, mask


class ScratchEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, dropout, width=128, layers=2, heads=4):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.positions = nn.Embedding(max_len, width)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=2 * width, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 2))

    def forward(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.drop(self.norm(self.tokens(ids) + self.positions(positions)))
        for block in self.blocks:
            x = block(x, src_key_padding_mask=~mask)
        pooled = x.masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.out(pooled)


class ScratchPlusEncoder(ScratchEncoder):
    def __init__(self, vocab_size, max_len, dropout, width, layers, heads,
                 pool, embedding_std, position_std):
        super().__init__(vocab_size, max_len, dropout, width, layers, heads)
        if pool != 'mean_max':
            raise ValueError('Unsupported scratch_plus_v1 pooling')
        nn.init.normal_(self.tokens.weight, std=embedding_std)
        nn.init.normal_(self.positions.weight, std=position_std)
        with torch.no_grad():
            self.tokens.weight[PAD].zero_()
        self.out = nn.Sequential(nn.LayerNorm(2 * width), nn.Dropout(dropout), nn.Linear(2 * width, 2))

    def forward(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.drop(self.norm(self.tokens(ids) + self.positions(positions)))
        for block in self.blocks:
            x = block(x, src_key_padding_mask=~mask)
        valid = mask.unsqueeze(-1)
        avg = x.masked_fill(~valid, 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        mx = x.masked_fill(~valid, -torch.inf).amax(1)
        mx = torch.where(valid.any(1), mx, 0)
        return self.out(torch.cat((avg, mx), dim=-1))


def from_local_bert(path, dropout):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from .data import BERT_HASHES, sha256
    for name, expected in BERT_HASHES.items():
        if sha256(path / name) != expected:
            raise ValueError(f'Unexpected upstream BERT file: {name}')
    conf = BertConfig.from_pretrained(str(path), local_files_only=True)
    conf.num_labels = 2
    conf.id2label = dict(enumerate(LABELS))
    conf.label2id = {v: k for k, v in conf.id2label.items()}
    conf.hidden_dropout_prob = conf.attention_probs_dropout_prob = conf.classifier_dropout = dropout
    model, info = BertForSequenceClassification.from_pretrained(
        str(path), config=conf, local_files_only=True, use_safetensors=True, output_loading_info=True)
    if set(info['missing_keys']) != {'classifier.weight', 'classifier.bias'} or info['mismatched_keys']:
        raise RuntimeError(f'Unexpected pretrained initialization: {info}')
    return model, BertTokenizerFast(vocab_file=str(path / 'vocab.txt'), do_lower_case=True), info


def logits(model, kind, ids, mask):
    if kind in ('scratch', 'scratch_plus_v1', 'wordpiece_repr_v1', 'wordpiece_local_order_v1'):
        return model(ids, mask)
    return model(input_ids=ids, attention_mask=mask).logits


def save_bundle(path, model, tokenizer, meta):
    path.mkdir(parents=True, exist_ok=True)
    put_json(path / 'model.json', meta)
    if meta['kind'] in ('scratch', 'scratch_plus_v1'):
        put_json(path / 'vocab.json', tokenizer)
    else:
        model.config.to_json_file(path / 'bert_config.json', use_diff=False)
        tokenizer.save_pretrained(str(path))
    temp = path / 'model.tmp'
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(temp))
    os.replace(temp, path / 'model.safetensors')


def load_bundle(path):
    meta = get_json(path / 'model.json')
    kind = meta['kind']
    if kind in ('scratch', 'scratch_plus_v1'):
        factory = ScratchEncoder if kind == 'scratch' else ScratchPlusEncoder
        model = factory(**meta['arch'])
        tokenizer = get_json(path / 'vocab.json')
    elif kind == 'wordpiece_repr_v1':
        from .repr_model import WordPieceTransformer, read_tokenizer
        model = WordPieceTransformer(**meta['arch'])
        tokenizer = read_tokenizer(path)
    elif kind == 'wordpiece_local_order_v1':
        from .local_order_model import LocalOrderTransformer
        from .repr_model import read_tokenizer
        model = LocalOrderTransformer(**meta['arch'])
        tokenizer = read_tokenizer(path)
    elif kind == 'pretrained':
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
        model = BertForSequenceClassification(BertConfig.from_json_file(str(path / 'bert_config.json')))
        tokenizer = BertTokenizerFast.from_pretrained(str(path), local_files_only=True)
    else:
        raise ValueError(f'Unsupported model kind: {kind}')
    model.load_state_dict(load_file(str(path / 'model.safetensors'), device='cpu'), strict=True)
    return model.cpu().eval(), tokenizer, meta


@torch.inference_mode()
def predict_one(model, tokenizer, meta, text):
    if not text.strip():
        raise ValueError('Enter non-empty text')
    ids, mask = batchize(tokenize([text], meta['kind'], tokenizer, meta['max_len']))
    score, label = logits(model, meta['kind'], ids, mask).softmax(-1).max(-1)
    return {'label': LABELS[label.item()], 'uncalibrated_score': score.item()}

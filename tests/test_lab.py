import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from cpu_sentiment import data, experiment, train
from cpu_sentiment.data import Row, audit, parse_fine
from cpu_sentiment.model import ScratchEncoder, batchize, fit_vocab, load_bundle, predict_one, save_bundle
from cpu_sentiment.util import get_json


def fixture_files(tmp_path, monkeypatch):
    contents = {
        'stsa.fine.train': '4 Joyful tale\n2 The show starts at noon\n0 Awful sound\n',
        'stsa.binary.train': '1 Joyful tale\n0 Awful sound\n',
        'stsa.fine.dev': '1 dreary ending\n3 glowing ending\n',
        'stsa.binary.dev': '0 dreary ending\n1 glowing ending\n',
        'stsa.fine.test': '4 JOYFUL   tale\n0 Cold scene\n',
        'stsa.binary.test': '1 JOYFUL   tale\n0 Cold scene\n',
    }
    for name, text in contents.items():
        (tmp_path / name).write_text(text, encoding='utf-8')
    monkeypatch.setattr(data, 'HASHES', {k: data.sha256(tmp_path / k) for k in contents})
    monkeypatch.setattr(data, 'EXPECTED', {'train': (3, 2), 'dev': (2, 2), 'test': (2, 2)})


def test_splits_neutral_filter_and_id_audit(tmp_path, monkeypatch):
    fixture_files(tmp_path, monkeypatch)
    splits = {s: data.load_split(tmp_path, s) for s in data.SPLITS}
    assert [r.id for r in splits['train']] == ['train:1', 'train:3']
    assert [r.label for r in splits['dev']] == [0, 1]
    report = audit(splits)
    assert not report['cross_split']['train:dev']
    assert report['cross_split']['train:test'] == [{'ids': ['train:1', 'test:1'], 'label_conflict': False}]
    assert 'JOYFUL' not in json.dumps(report)
    assert fit_vocab([r.text for r in splits['train']], 32).get('glowing') is None


def test_bad_label_and_hash(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        parse_fine(['7 synthetic sentence'], 'dev')
    fixture_files(tmp_path, monkeypatch)
    with (tmp_path / 'stsa.fine.train').open('a') as f:
        f.write('4 Different text\n')
    with pytest.raises(ValueError, match='Unexpected SST file'):
        data.load_split(tmp_path, 'train')


def toy(meta_overrides=None):
    vocab = fit_vocab(['lovely view', 'awful noise'], 32)
    arch = dict(vocab_size=len(vocab)+2, max_len=12, dropout=0., width=16, layers=1, heads=2)
    meta = {'kind': 'scratch', 'max_len': 12, 'arch': arch}
    meta.update(meta_overrides or {})
    return ScratchEncoder(**arch).eval(), vocab, meta


def test_padding_attention_and_masked_pool_are_invariant():
    m, _, _ = toy()
    with torch.inference_mode():
        a = m(torch.tensor([[2, 3]]), torch.tensor([[True, True]]))
        b = m(torch.tensor([[2, 3, 4, 5]]), torch.tensor([[True, True, False, False]]))
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    _, mask = batchize([[1, 2], [1]])
    assert mask.tolist() == [[True, True], [True, False]]


def test_scratch_reload_and_prediction(tmp_path):
    model, vocab, meta = toy()
    save_bundle(tmp_path, model, vocab, meta)
    reloaded, vocab2, meta2 = load_bundle(tmp_path)
    assert (vocab, meta) == (vocab2, meta2)
    assert predict_one(model, vocab, meta, 'lovely view') == predict_one(reloaded, vocab2, meta2, 'lovely view')
    with pytest.raises(ValueError, match='non-empty'):
        predict_one(model, vocab, meta, '  ')
    assert {p.suffix for p in tmp_path.iterdir()} == {'.json', '.safetensors'}


def test_bert_reload_with_synthetic_tokenizer(tmp_path):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    vocab = tmp_path / 'tiny-vocab.txt'
    vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nexcellent\n', encoding='utf-8')
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    config = BertConfig(vocab_size=6, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=16)
    model = BertForSequenceClassification(config).eval()
    meta = {'kind': 'pretrained', 'max_len': 8}
    dest = tmp_path / 'bundle'
    save_bundle(dest, model, tok, meta)
    m2, t2, meta2 = load_bundle(dest)
    assert predict_one(model, tok, meta, 'Excellent') == predict_one(m2, t2, meta2, 'Excellent')


def test_chat_cli_one_shot_and_interactive(tmp_path):
    save_bundle(tmp_path, *toy())
    cmd = [sys.executable, '-m', 'cpu_sentiment.cli', 'chat', '--model', str(tmp_path)]
    one = subprocess.run(cmd + ['--text', 'A lovely sight'], capture_output=True, text=True, check=True)
    got = json.loads(one.stdout)
    assert got['label'] in ('negative', 'positive')
    assert .5 <= got['uncalibrated_score'] <= 1
    tty = subprocess.run(cmd, input='A lovely sight\n/quit\n', capture_output=True, text=True, check=True)
    assert 'uncalibrated' in tty.stdout and got['label'] in tty.stdout


def test_training_smoke_never_reads_test(tmp_path, monkeypatch):
    rows = [Row('fixture:1', 'wonderful birds', 1), Row('fixture:2', 'dreadful rain', 0)]
    seen = []
    def fake_load(path, split):
        assert split in ('train', 'dev')
        seen.append(split)
        return rows
    monkeypatch.setattr(train, 'load_split', fake_load)
    args = SimpleNamespace(kind='scratch', resume=False, seed=2, lr=.001, dropout=.1, epochs=2,
                           patience=2, batch=2, max_len=8, vocab_cap=32, width=16, layers=1, heads=2,
                           threads=1, benchmark_steps=0, max_seconds=0, out=tmp_path/'run', data=tmp_path)
    train.fit(args)
    record = get_json(args.out/'run.json')
    assert record['status'] == 'time_limit' and seen == ['train', 'dev']
    args.resume = True
    train.fit(args)
    record = get_json(args.out/'run.json')
    assert [x['epoch'] for x in record['history']] == [1, 2]
    assert record['status'] == 'complete'
    assert seen == ['train', 'dev', 'train', 'dev']


def test_rank_and_repeat_test_guard(tmp_path):
    val = {'accuracy': .8, 'macro_f1': .79}
    records = [dict(id=i, best={'validation': val}) for i in ('run-b', 'run-a')]
    assert experiment.rank(records)[0]['id'] == 'run-a'
    freeze = tmp_path / 'freeze.json'
    freeze.write_text('{}')
    marker = tmp_path / 'marker.txt'
    experiment.claim_test(marker, freeze)
    with pytest.raises(FileExistsError):
        experiment.claim_test(marker, freeze)


def test_metrics_label_order():
    report = train.scores([0, 0, 1, 1], [0, 1, 1, 1])
    assert report['accuracy'] == .75
    assert report['confusion_matrix'] == [[1, 1], [0, 2]]
    assert report['wilson_95'][0] < .75 < report['wilson_95'][1]


def test_frozen_end_to_end_rejects_tamper_before_test(tmp_path, monkeypatch):
    runs, output = tmp_path/'runs', tmp_path/'out'
    frozen = tmp_path/'frozen.json'
    candidate = runs/'scratch-fixture'
    rows = {
        'train': [Row('train:1', 'glowing lovely garden', 1), Row('train:2', 'lovely bright garden', 1),
                  Row('train:3', 'awful dreary rain', 0), Row('train:4', 'dreary bitter rain', 0)],
        'dev': [Row('dev:1', 'lovely light', 1), Row('dev:2', 'dreary weather', 0)],
        'test': [Row('test:1', 'lovely chair', 1), Row('test:2', 'dreary wall', 0)],
    }
    loaded_test = []
    def load(path, split):
        if split == 'test':
            assert (output/'test-opened.txt').exists()
            loaded_test.append(split)
        return rows[split]
    monkeypatch.setattr(train, 'load_split', load)
    monkeypatch.setattr(experiment, 'load_split', load)
    train.fit(SimpleNamespace(kind='scratch', resume=False, seed=2, lr=.001, dropout=.1, epochs=1,
                              patience=2, batch=2, max_len=8, vocab_cap=32, width=16, layers=1, heads=2,
                              threads=1, benchmark_steps=0, max_seconds=60, out=candidate, data=tmp_path))
    experiment.baseline(SimpleNamespace(data=tmp_path, out=runs/'baseline.json', threads=1))
    experiment.freeze(SimpleNamespace(runs=runs, out=frozen))
    args = SimpleNamespace(freeze=frozen, runs=runs, out=output, data=tmp_path, threads=1)
    vocab = candidate/'best'/'epoch-1'/'vocab.json'
    correct = vocab.read_bytes()
    vocab.write_bytes(correct + b' ')
    with pytest.raises(ValueError, match='Frozen inputs changed'):
        experiment.evaluate(args)
    assert not (output/'test-opened.txt').exists()
    assert loaded_test == []
    vocab.write_bytes(correct)
    experiment.evaluate(args)
    assert get_json(output/'metrics.json')['models']['scratch']['test']['n'] == 2
    with pytest.raises(FileExistsError, match='Test already opened'):
        experiment.evaluate(args)
    assert loaded_test == ['test']

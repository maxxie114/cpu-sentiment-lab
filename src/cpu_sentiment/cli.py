import argparse
import json
from pathlib import Path

from .util import cpu, put_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog='sentiment', description='CPU-only sentiment research lab')
    parser.add_argument('--threads', default=1, type=int, choices=(1, 2))
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare', help='Download and verify data; audit train/dev only')
    prep.add_argument('--data', type=Path, required=True)
    prep.add_argument('--bert', type=Path)
    prep.add_argument('--audit', type=Path)
    train = sub.add_parser('train', help='Train or time a candidate using train/dev only')
    train.add_argument('--kind', choices=('scratch', 'pretrained'), required=True)
    train.add_argument('--data', type=Path, required=True)
    train.add_argument('--out', type=Path, required=True)
    train.add_argument('--bert', type=Path)
    train.add_argument('--lr', type=float, required=True)
    train.add_argument('--dropout', type=float, default=.15)
    train.add_argument('--resume', action='store_true')
    for arg, default in [('epochs', 8), ('patience', 3), ('batch', 48), ('max-len', 64), ('seed', 17),
                         ('vocab-cap', 8000), ('width', 128), ('layers', 2), ('heads', 4),
                         ('benchmark-steps', 0), ('max-seconds', 1800)]:
        train.add_argument('--'+arg, type=int, default=default)
    baseline = sub.add_parser('baseline', help='Fit and record TF-IDF/logistic regression on train/dev')
    baseline.add_argument('--data', type=Path, required=True)
    baseline.add_argument('--out', type=Path, required=True)
    freeze = sub.add_parser('freeze', help='Lock validation selections before test evaluation')
    freeze.add_argument('--runs', type=Path, required=True)
    freeze.add_argument('--out', type=Path, required=True)
    evaluate = sub.add_parser('evaluate', help='One test pass for the frozen comparison')
    evaluate.add_argument('--data', type=Path, required=True)
    evaluate.add_argument('--runs', type=Path, required=True)
    evaluate.add_argument('--freeze', type=Path, required=True)
    evaluate.add_argument('--out', type=Path, required=True)
    chat = sub.add_parser('chat', help='Run local binary classification interactively or with --text')
    chat.add_argument('--model', type=Path, required=True)
    chat.add_argument('--text')
    a = parser.parse_args(argv)
    if a.action == 'prepare':
        from .data import BERT_HASHES, BERT_SOURCE, HASHES, SOURCE, audit, fetch_files, load_split
        fetch_files(a.data, SOURCE, HASHES)
        if a.bert:
            fetch_files(a.bert, BERT_SOURCE, BERT_HASHES)
        report = audit({s: load_split(a.data, s) for s in ('train', 'dev')})
        if a.audit:
            put_json(a.audit, report)
        print(json.dumps(report))
        return
    cpu(a.threads)
    if a.action == 'train':
        if a.kind == 'pretrained' and not a.bert:
            parser.error('pretrained requires --bert')
        if min(a.epochs, a.patience, a.batch, a.width, a.layers, a.heads, a.max_seconds) < 1 or a.max_len < 4 or a.vocab_cap < 3 or a.benchmark_steps < 0 or not 0 <= a.dropout < 1 or not 0 < a.lr < 1:
            parser.error('Invalid training configuration')
        from .train import fit
        fit(a)
    elif a.action == 'chat':
        from .model import load_bundle, predict_one
        model, tok, meta = load_bundle(a.model)
        def classify(line):
            print(json.dumps(predict_one(model, tok, meta, line)))
        if a.text is not None:
            if not a.text.strip():
                parser.error('--text must not be empty')
            classify(a.text)
        else:
            print('Binary English sentiment. Scores are uncalibrated. Type /quit to exit.')
            while True:
                try:
                    line = input('you> ').strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if line == '/quit':
                    break
                if line:
                    classify(line)
    else:
        from . import experiment
        getattr(experiment, a.action)(a)


if __name__ == '__main__':
    main()

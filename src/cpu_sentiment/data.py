"""Pinned, sentence-only SST ingestion. Test labels are parsed only on request."""
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from urllib.request import urlopen

REV = 'd61ded09c99c0199d8c5bca946cd65864de2b296'
SOURCE = f'https://raw.githubusercontent.com/harvardnlp/sent-conv-torch/{REV}/data/'
BERT_REV = '30b0a37ccaaa32f332884b96992754e246e48c5f'
BERT_SOURCE = f'https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/{BERT_REV}/'
BERT_HASHES = {
    'config.json': '508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39',
    'model.safetensors': '7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
}
SPLITS = ('train', 'dev', 'test')
EXPECTED = {'train': (8544, 6920), 'dev': (1101, 872), 'test': (2210, 1821)}
HASHES = {
    'stsa.binary.dev': '02fedc82855dbdcabe82c65ed1af6c6570788eaac51073cdb35ee8c7784426d1',
    'stsa.binary.test': '6a80dc9b9a0db2d3b37f2f809304febad31c90ab67a5b4157b7d9f881c53ef5b',
    'stsa.binary.train': '71c04bcc41291fa47454dd670df701b14ee9249156babeaac404cfe2c8d74338',
    'stsa.fine.dev': 'b2f76c62b960f9fda5c6d751edb125abab4f878eb94a8754239b7f4af647f4c3',
    'stsa.fine.test': '0e2ebb450c231f7b3d67fc932066e7bb26ae7bad8c88488f45ed44ef02eb3c73',
    'stsa.fine.train': '9b52b5f686ed438d4d0274c385369251b3d579b578fddd340ba8a9bae2ca4bee',
}


@dataclass(frozen=True)
class Row:
    id: str
    text: str
    label: int


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_files(folder, base, hashes):
    from shutil import copyfileobj
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in sorted(hashes.items()):
        dest = folder / name
        if dest.exists() and sha256(dest) == expected:
            continue
        temp = dest.with_suffix(dest.suffix + '.part')
        with urlopen(base + name, timeout=45) as stream, temp.open('wb') as out:
            copyfileobj(stream, out)
        if sha256(temp) != expected:
            temp.unlink()
            raise ValueError(f'Checksum failed for {name}')
        temp.replace(dest)


def canonical(text):
    # Used for equality audit, not model features.
    text = re.sub(r'-lrb-|-rrb-', lambda m: '(' if m[0] == '-lrb-' else ')', text.casefold())
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def parse_fine(lines, split):
    rows = []
    for i, line in enumerate(lines, start=1):
        label, text = line.rstrip('\n').split(maxsplit=1)
        label = int(label)
        if not 0 <= label <= 4 or not text.strip():
            raise ValueError(f'Malformed row {split}:{i}')
        if label != 2:
            rows.append(Row(f'{split}:{i}', text.strip(), int(label > 2)))
    return rows


def load_split(folder, split):
    if split not in SPLITS:
        raise ValueError('Expected train, dev, or test')
    fine = folder / f'stsa.fine.{split}'
    binary = folder / f'stsa.binary.{split}'
    for p in (fine, binary):
        if sha256(p) != HASHES[p.name]:
            raise ValueError(f'Unexpected SST file: {p.name}')
    # Read one published official split at a time; binary files are an independent
    # representation from the same mirror, checked by normalized text + label.
    lines = fine.read_text(encoding='utf-8').splitlines()
    rows = parse_fine(lines, split)
    check = [line.split(maxsplit=1) for line in binary.read_text(encoding='utf-8').splitlines()]
    if (len(lines), len(rows)) != EXPECTED[split]:
        raise ValueError(f'Unexpected split size: {split}')
    if Counter((canonical(r.text), r.label) for r in rows) != Counter((canonical(s), int(y)) for y, s in check):
        raise ValueError(f'Binary and five-way mirror files disagree: {split}')
    return rows


def audit(splits):
    groups = {}
    report = {'splits': {}, 'cross_split': {}}
    for name, rows in splits.items():
        group = defaultdict(list)
        for r in rows:
            group[canonical(r.text)].append(r)
        groups[name] = group
        report['splits'][name] = {
            'n': len(rows), 'negative': sum(r.label == 0 for r in rows),
            'positive': sum(r.label == 1 for r in rows),
            'within_duplicate_ids': [[r.id for r in group[k]] for k in sorted(group) if len(group[k]) > 1],
        }
    for a, b in combinations(groups, 2):
        report['cross_split'][f'{a}:{b}'] = [
            {'ids': [r.id for r in groups[a][k] + groups[b][k]],
             'label_conflict': len({r.label for r in groups[a][k] + groups[b][k]}) > 1}
            for k in sorted(groups[a].keys() & groups[b].keys())]
    return report

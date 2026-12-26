"""Pinned train-only SST-2 expansion (no validation/test shard code path)."""
from collections import Counter, defaultdict
from pathlib import Path
import re

from .data import HASHES, SOURCE, Row, canonical, fetch_files, sha256
from .model import words

REV = '8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb'
SOURCE_PLUS = f'https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{REV}/data/'
SHARD = 'train-00000-of-00001.parquet'
SHARD_SHA = 'c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09'


def prepare(folder):
    fetch_files(folder / 'sst', SOURCE, {k: v for k, v in HASHES.items() if k.endswith(('.train', '.dev'))})
    fetch_files(folder, SOURCE_PLUS, {SHARD: SHARD_SHA})


def key(text):
    text = re.sub(r"\s*(['’])\s*", "'", canonical(text))
    return ' '.join(words(text))


def read_phrases(path: Path):
    import pyarrow.parquet as pq
    if path.name != SHARD or sha256(path) != SHARD_SHA:
        raise ValueError('Expected exactly the pinned official SST-2 training shard')
    table = pq.read_table(path, columns=['idx', 'sentence', 'label'])
    if len(table) != 67349:
        raise ValueError('Wrong source row count')
    out = []
    for i, row in enumerate(table.to_pylist()):
        if row['idx'] != i or row['label'] not in (0, 1) or not row['sentence'].strip():
            raise ValueError(f'Unexpected training row {i}')
        out.append(Row(f'glue-train:{i}', row['sentence'].strip(), row['label']))
    return out


def counts(rows):
    c = Counter(r.label for r in rows)
    return {'n': len(rows), 'negative': c[0], 'positive': c[1]}


def merge(roots, phrases, dev_texts):
    """Exclude dev texts, drop all contradictory groups; retain one row per normalized key."""
    dev_keys = {key(t) for t in dev_texts}
    group = defaultdict(list)
    overlaps = Counter()
    overlap_keys = set()
    for src, rows in [('roots', roots), ('phrases', phrases)]:
        for row in rows:
            k = key(row.text)
            if k in dev_keys:
                overlaps[src] += 1
                overlap_keys.add(k)
            else:
                group[k].append(row)
    conflicts = {k for k, rows in group.items() if len({r.label for r in rows}) > 1}
    dropped = sum(len(group[k]) for k in conflicts)
    kept = [rows[0] for k, rows in group.items() if k not in conflicts]
    root_group = defaultdict(list)
    for r in roots:
        if key(r.text) not in dev_keys:
            root_group[key(r.text)].append(r)
    roots_unique = [rows[0] for rows in root_group.values() if len({r.label for r in rows}) == 1]
    report = {'raw_roots': counts(roots), 'raw_glue_train': counts(phrases), 'dev_overlap_root_rows': overlaps['roots'],
              'dev_overlap_phrase_rows': overlaps['phrases'], 'dev_overlap_keys': len(overlap_keys),
              'conflict_groups': len(conflicts), 'conflict_rows': dropped,
              'duplicate_rows_removed': sum(len(rows)-1 for k, rows in group.items() if k not in conflicts),
              'root_key_matches_in_raw_glue': len({key(r.text) for r in roots} & {key(r.text) for r in phrases}),
              'matched_roots': counts(roots_unique), 'expanded': counts(kept),
              'root_rows_removed_for_control': len(roots)-len(roots_unique),
              'source_revision': REV, 'source_sha256': SHARD_SHA, 'source_url': SOURCE_PLUS + SHARD}
    return roots_unique, kept, report

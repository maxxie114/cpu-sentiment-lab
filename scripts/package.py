#!/usr/bin/env python3
"""Assemble handoff artifacts from the frozen state; never traverse data/cache."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


SOURCE_ROOT_FILES = ('.gitignore', 'LICENSE', 'README.md', 'pyproject.toml', 'requirements.txt')
SOURCE_SUBTREES = ('.github', 'docs', 'reports', 'scripts', 'src/cpu_sentiment', 'tests')
SOURCE_SUFFIXES = ('.json', '.log', '.md', '.py', '.sh', '.svg', '.txt', '.yml')


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def validated_zip(path):
    with ZipFile(path) as archive:
        broken = archive.testzip()
        if broken:
            raise ValueError(f'Corrupt zip entry: {broken}')
        assert all('..' not in Path(n).parts and not n.startswith('/') for n in archive.namelist())
        print(f'{path.name}: {len(archive.namelist())} entries, {path.stat().st_size:,} bytes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    source, work, out = args.source, args.work, args.out
    out.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((work/'frozen.json').read_text())
    reports = source/'reports'
    metrics = json.loads((reports/'metrics.json').read_text())
    if metrics['freeze_sha256'] != digest(work/'frozen.json'):
        raise ValueError('Final metrics do not match the frozen inputs')
    deliverables = []
    srczip = out/'cpu-sentiment-lab-source.zip'
    files = [source/n for n in SOURCE_ROOT_FILES]
    for d in SOURCE_SUBTREES:
        files += [x for x in (source/d).rglob('*') if x.is_file() and x.suffix in SOURCE_SUFFIXES]
    with ZipFile(srczip, 'w', compression=ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(files):
            if path.is_symlink():
                raise ValueError(f'Unexpected symlink {path}')
            z.write(path, Path('cpu-sentiment-lab')/path.relative_to(source))
    validated_zip(srczip)
    deliverables.append(srczip)
    for kind, winner in freeze['winners'].items():
        root = work/'runs'/winner['bundle']
        prefix = Path(f"cpu-sentiment-{winner['id']}")
        path = out/f'{prefix}.zip'
        with ZipFile(path, 'w', compression=ZIP_DEFLATED, compresslevel=6) as z:
            for name, sha in sorted(winner['files'].items()):
                if Path(name).name != name or digest(root/name) != sha:
                    raise ValueError(f'Bundle drift: {name}')
                z.write(root/name, prefix/name)
            z.write(source/'docs'/'MODEL_CARD.md', prefix/'MODEL_CARD.md')
            z.write(source/'docs'/'DATA_CARD.md', prefix/'DATA_CARD.md')
            notice = (f"Checkpoint: {winner['id']} (epoch {winner['epoch']}). "
                      'No raw SST data or optimizer state is included. '
                      'The project source MIT license is not a license to SST data or derived model weights.\n')
            if kind == 'pretrained':
                notice += ('Contains modified upstream BERT weights and unchanged WordPiece vocabulary from Google.\n'
                           'Upstream: https://huggingface.co/google/bert_uncased_L-2_H-128_A-2\n'
                           'Revision: 30b0a37ccaaa32f332884b96992754e246e48c5f\n'
                           'Upstream assets licensed Apache-2.0, included as LICENSE-APACHE-2.0.txt.\n'
                           'Local changes: replaced the pretraining heads and fine-tuned for sentiment.\n')
                z.write(work/'Apache-2.0.txt', prefix/'LICENSE-APACHE-2.0.txt')
            z.writestr(str(prefix/'NOTICE.txt'), notice)
        validated_zip(path)
        deliverables.append(path)
    for name in ['metrics.json', 'experiments.json', 'validation-curves.svg']:
        path = out/name
        shutil.copyfile(reports/name,path)
        deliverables.append(path)
    sums = ''.join(f'{digest(p)}  {p.name}\n' for p in sorted(deliverables))
    (out/'SHA256SUMS.txt').write_text(sums, encoding='ascii')
    print(sums, end='')


if __name__ == '__main__':
    main()

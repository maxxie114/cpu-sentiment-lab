"""Recount a completed validation-only robustness screen and archive its weights."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    here = Path(__file__).resolve().parent
    freeze = json.loads((run / 'freeze.json').read_text())
    complete = json.loads((run / 'complete.json').read_text())
    assert complete['status'] == 'validation_gate_failed'
    assert complete['test_accessed'] is False
    assert not (run / 'nomination.json').exists()
    for name, key in [('train.py', 'source_sha256'), ('PLAN.md', 'plan_sha256')]:
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == freeze[key]
    result = json.loads((run / 'results.json').read_text())
    assert len(result['candidates']) == 2 and result['test_accessed'] is False
    recount = {}
    lines = [
        '# Phrase-dropout robustness: validation gate failed', '',
        'Two fixed continuations tested whether masking lexical evidence during training '
        'improves the standalone phrase Transformer. Each trained for 1,200 updates and '
        'produced one candidate by averaging weights from updates 600, 900 and 1,200. '
        'Neither candidate passed both prespecified validation gates. **No official '
        'test evaluation was performed.**', '',
        '| Phrase dropout | IMDb dev correct / 3,078 | SST dev correct / 872 | Both gates |',
        '|---|---:|---:|---|',
        '| Required | 2,873 | 702 | — |',
    ]
    for row in result['candidates']:
        assert not row['passes_gate']
        assert hashlib.sha256(Path(row['file']).read_bytes()).hexdigest() == row['weights_sha256']
        counts = {}
        for domain in ('imdb', 'sst'):
            with np.load(run / f"{row['name']}-{domain}.npz") as data:
                count = int(np.count_nonzero((data['logits'] > 0) == data['labels']))
                n = len(data['labels'])
            assert count == row['validation'][domain]['correct']
            assert n == row['validation'][domain]['n']
            recount[row['name'] + '/' + domain] = {'correct': count, 'n': n}
            counts[domain] = count
        assert not all(counts[d] >= freeze['minimum_correct'][d] for d in counts)
        lines.append(f"| {row['rate']:.0%} | {counts['imdb']} | {counts['sst']} | Failed |")
    lines += [
        '', 'The preceding model remains at **91.960% IMDb / 79.901% SST**, versus '
        'the classical teacher’s **91.972% / 79.023%**. It misses the strict IMDb '
        'requirement by three decisions. This failed development screen does not '
        'change those official scores or establish an improvement.', '',
        'This was an adaptive follow-up after the preceding benchmark result was '
        'known. Development data have been reused across studies. No test errors '
        'were used for training or selection. Neither masking rate was selected '
        'for deployment, and the acceptance gate was not relaxed.', '',
        'The model remains a single attention-based Transformer at inference. '
        'Teacher margins and per-feature explanation targets are training-only; '
        'no classical model or auxiliary prediction head is needed at inference.', '',
        '[Training protocol](PLAN.md) · [Frozen recipe](results/freeze.json) · '
        '[Validation records](results/results.json) · [Independent recount](results/recount.json)', '',
        '```bash',
        'python experiments/phrase_robustness_v1/train.py --parent /path/to/phrase-run --out /path/to/new-run',
        'python experiments/phrase_robustness_v1/report.py --run /path/to/new-run',
        '```', '',
    ]
    out = here / 'results'
    out.mkdir(exist_ok=True)
    for name in ('freeze.json', 'results.json', 'complete.json'):
        shutil.copy2(run / name, out / name)
    (out / 'recount.json').write_text(json.dumps(recount, indent=2) + '\n')
    (here / 'README.md').write_text('\n'.join(lines))
    archive = run / 'phrase-robustness-v1.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run.rglob('*')):
            if path.suffix in ('.json', '.npz', '.safetensors'):
                z.write(path, path.relative_to(run))
        z.write(out / 'recount.json', 'recount.json')
    print(json.dumps({'archive': str(archive), 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'recount': recount}))


if __name__ == '__main__':
    main()

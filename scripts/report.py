#!/usr/bin/env python3
"""Build text/JSON/SVG reports without reading any corpus inputs."""
import argparse
import html
import json
import math
import shutil
import statistics
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def dump(p, val):
    p.write_text(json.dumps(val, indent=2, sort_keys=True)+'\n', encoding='utf-8')


def pct(x):
    return f'{100*x:.2f}%'


def curve(path, candidates):
    width, height = 1000, 405
    colors = ('#155e75', '#c2410c', '#6d28d9', '#3f6212', '#be123c', '#1e40af', '#0f766e', '#854d0e')
    runs = [r for r in candidates if r['history']]
    n = max(len(r['history']) for r in runs)
    values = [e['validation']['accuracy'] for r in runs for e in r['history']]
    low_tick, high_tick = min(5, math.floor(10*min(values))), max(9, math.ceil(10*max(values)))
    lo, hi = low_tick/10, high_tick/10
    def x(i):
        return 80 + 610*(i-1)/max(1,n-1)
    def y(v):
        return 340 - 270*(v-lo)/(hi-lo)
    def label(x0, y0, t, size=15):
        return f'<text x="{x0}" y="{y0}" fill="#17253b" font-size="{size}">{html.escape(t)}</text>'
    body = ['<rect width="100%" height="100%" fill="#f8fafc"/>',
            label(34, 42, 'Validation accuracy across CPU training epochs', 24)]
    for tick in range(low_tick, high_tick+1):
        v = tick/10
        y0 = y(v)
        body += [f'<path d="M80 {y0} H690" stroke="#d6e0ea"/>', label(30,y0+5,f'{v:.0%}')]
    for i in range(1,n+1):
        body.append(label(x(i)-5,363,str(i)))
    body.append(label(360,391,'Epoch'))
    for idx, r in enumerate(runs):
        c = colors[idx % len(colors)]
        series = [(x(e['epoch']), y(e['validation']['accuracy'])) for e in r['history']]
        points = ' '.join(f'{a:.2f},{b:.2f}' for a,b in series)
        dash = ' stroke-dasharray="6 4"' if r['config']['kind']=='scratch' else ''
        body.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="2.5"{dash}/>')
        body += [f'<circle cx="{a}" cy="{b}" r="2.5" fill="{c}"/>' for a,b in series]
        y0 = 95+idx*28
        body += [f'<path d="M720 {y0} H752" stroke="{c}" stroke-width="3"{dash}/>',
                 label(762,y0+5,r['id'])]
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                    f'viewBox="0 0 {width} {height}" role="img" aria-label="Validation accuracy by epoch" '
                    'font-family="system-ui, sans-serif">\n'+'\n'.join(body)+'\n</svg>\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('reports', type=Path)
    parser.add_argument('--final', action='store_true')
    a = parser.parse_args()
    w, out = a.work, a.reports
    out.mkdir(parents=True, exist_ok=True)
    records = [read(f) for f in sorted((w/'runs').glob('*/run.json'))]
    base = read(w/'runs'/'baseline.json') if (w/'runs'/'baseline.json').exists() else None
    bench = [r for r in records if r['config']['benchmark_steps']]
    candidates = [r for r in records if not r['config']['benchmark_steps']]
    status = {
        'hardware': (out/'hardware.txt').name, 'device': 'cpu', 'test_opened': (w/'final'/'test-opened.txt').exists(),
        'training_seconds_recorded': sum(r.get('training_seconds', 0) for r in records) + (base['training_seconds'] if base else 0),
        'baseline_dev': None if not base else base['validation'],
        'runs': [{'id': r['id'], 'status': r['status'], 'epochs_logged': len(r['history']),
                  'best_dev': None if not r['best'] else r['best']['validation']} for r in records],
    }
    dump(out/'status.json', status)
    if not a.final:
        return
    dump(out/'experiments.json', {'device': 'cpu', 'benchmarks': bench, 'baseline': base, 'candidates': candidates})
    for name in ['metrics.json', 'duplicate-audit.json', 'test-opened.txt']:
        shutil.copyfile(w/'final'/name, out/name)
    shutil.copyfile(w/'frozen.json', out/'frozen.json')
    results = read(out/'metrics.json')
    dupes = read(out/'duplicate-audit.json')
    curve(out/'validation-curves.svg', candidates)
    lines = ['# Measured results', '',
             f"Final chat checkpoint: **`{results['selected']}`**, selected on validation only. Test results below come from one locked comparison using 1,821 labeled Stanford SST sentence roots.",
             '', '| Frozen representative | Parameters | Dev accuracy | Dev macro F1 | Test accuracy | Test macro F1 | Test accuracy Wilson 95% CI |',
             '|---|---:|---:|---:|---:|---:|---:|']
    names = {'baseline': 'TF-IDF + logistic regression', 'scratch': 'Scratch Transformer', 'pretrained': 'Fine-tuned Google BERT'}
    for kind in ('baseline', 'scratch', 'pretrained'):
        if kind not in results['models']:
            continue
        r = results['models'][kind]
        v, t = r['validation'], r['test']
        name = names[kind] + (f" (`{r['id']}`)" if 'id' in r else '')
        ci = '–'.join(map(pct,t['wilson_95']))
        lines.append(f"| {name} | {r['parameters']:,} | {pct(v['accuracy'])} | {v['macro_f1']:.4f} | {pct(t['accuracy'])} | {t['macro_f1']:.4f} | {ci} |")
    lines += ['', 'Confusion matrices (rows actual; columns predicted; class order negative, positive):', '']
    for kind,r in results['models'].items():
        lines.append(f"- {names[kind]}: `{r['test']['confusion_matrix']}`")
    lat = results['selected_cpu_latency']
    lines += ['', f"Selected model CPU latency: **{lat['p50']:.3f} ms p50 / {lat['p95']:.3f} ms p95** on {results['threads']} threads. Batch 1, includes tokenization and model forward, 70 synthetic probe timings after 30 warm-ups, excludes load time.",
              f"Total timed fitting and benchmark steps (including the baseline's initial fit): {status['training_seconds_recorded']:.1f} s. Median and tail timings are host-specific.",
              '', '## Development study', '', '![Validation accuracy by epoch](validation-curves.svg)', '',
              '| Run | Seed | LR | Dropout | Best epoch / run epochs | Dev acc. | Macro F1 | Train s | Peak process MiB | Stop |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in candidates:
        c,b = r['config'],r['best']
        lines.append(f"| `{r['id']}` | {c['seed']} | {c['lr']:g} | {c['dropout']:g} | {b['epoch']} / {len(r['history'])} | {pct(b['validation']['accuracy'])} | {b['validation']['macro_f1']:.4f} | {r['training_seconds']:.1f} | {r['peak_rss_mib']:.1f} | {r['status']} |")
    lines += ['', 'Three-seed validation aggregates for the pilot variant replicated in each family (mean ± sample SD, percentage points):', '']
    for kind in ('scratch','pretrained'):
        groups = {}
        for r in candidates:
            if r['config']['kind']==kind:
                key=r['id'].rsplit('-s',1)[0]
                groups.setdefault(key,[]).append(r['best']['validation']['accuracy'])
        for key,vals in groups.items():
            if len(vals)==3:
                lines.append(f'- `{key}`: {pct(statistics.mean(vals))} ± {100*statistics.stdev(vals):.2f} pp.')
    lines += ['', '## Timing benchmark (24 training steps; not eligible)', '',
              '| Run | Parameters | Examples/sec | Train seconds | Peak process MiB |', '|---|---:|---:|---:|---:|']
    for r in bench:
        lines.append(f"| `{r['id']}` | {r['parameters']:,} | {r['benchmark']['examples_per_second']:.1f} | {r['training_seconds']:.2f} | {r['peak_rss_mib']:.1f} |")
    lines += ['', '## Duplicate audit and limitations', '']
    for k,v in dupes['splits'].items():
        lines.append(f"- {k}: {v['n']:,} rows, {len(v['within_duplicate_ids'])} within-split exact-normalized duplicate groups.")
    for k,v in dupes['cross_split'].items():
        lines.append(f'- {k}: {len(v)} cross-split exact-normalized duplicate groups.')
    lines += ['', 'No rows were removed for duplication; original membership was preserved. This does not rule out paraphrases or overlap with BERT pretraining. See the data and model cards for interpretation limits.',
              '', '## Authored behavior probes (not test examples)', '', '| Probe | Text | Label | Uncalibrated score |', '|---|---|---|---:|']
    for p in results['selected_synthetic_probes']:
        lines.append(f"| {p['probe']} | {p['text']} | {p['label']} | {p['uncalibrated_score']:.3f} |")
    lines += ['', 'The selected model labeled the direct-praise probe and the ultimately positive negation probe negative. It also labeled the neutral schedule sentence negative with a high score. Neutral and mixed probes have no defensible binary gold label; high softmax scores are not evidence of reliable confidence. An ID-only held-out error sample is in `metrics.json`.',
              '', 'Machine-readable records: `experiments.json`, `frozen.json`, `metrics.json`, `duplicate-audit.json`, and `status.json`.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

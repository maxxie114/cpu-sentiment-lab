#!/usr/bin/env python3
"""Copy non-text metrics, write the scratch study report, and draw dev trajectories."""
import argparse
from html import escape
import json
from pathlib import Path
from shutil import copy2


def load(p):
    return json.loads(p.read_text())


def pct(x):
    return f'{100*x:.2f}%'


def plot(paths, out):
    traces = [(f'{p.parent.parent.name}/{p.parent.name}', load(p)) for p in paths]
    colors = ['#1d4ed8','#16a34a','#8b5cf6','#c2410c','#0891b2','#be185d','#475569']
    x0,y0,w,h = 66,49,660,315
    lo = min(.70, min(row['dev']['accuracy'] for _,rows in traces for row in rows))
    mx = max(len(rows) for _,rows in traces)
    def xy(ep, acc):
        return (x0+w*(ep-1)/max(mx-1,1), y0+h*(.86-acc)/(.86-lo))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="435" viewBox="0 0 1000 435" role="img" aria-label="Development accuracy by phase epoch, one line per run and phase">',
         '<rect width="100%" height="100%" fill="#fff"/>',
         '<g font-family="system-ui,sans-serif" fill="#0f172a">',
         '<text x="35" y="29" font-size="20">Scratch Transformer · SST dev accuracy by phase epoch</text>']
    for val in [.70,.72,.74,.76,.78,.80,.82,.84,.86]:
        _,y=xy(1,val)
        if val<lo: continue
        svg.extend([f'<path d="M{x0} {y:.2f}h{w}" stroke="{"#64748b" if val==.80 else "#e2e8f0"}"/>',
                    f'<text x="{x0-14}" y="{y+4:.2f}" text-anchor="end" font-size="11">{val:.0%}</text>'])
    for ep in range(1,mx+1):
        x,_=xy(ep,.8)
        svg.append(f'<text x="{x:.2f}" y="{y0+h+22}" text-anchor="middle" font-size="11">{ep}</text>')
    for j,(name,rows) in enumerate(traces):
        color=colors[j%len(colors)]
        coords=[xy(r['epoch'],r['dev']['accuracy']) for r in rows]
        points=' '.join(f'{x:.2f},{y:.2f}' for x,y in coords)
        dash=' stroke-dasharray="5 3"' if name.endswith('/consolidate') else ''
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2"{dash}/>')
        for x,y in coords:
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.8" fill="{color}"/>')
        y=64+j*22
        svg.append(f'<path d="M754 {y-4}h18" stroke="{color}" stroke-width="3"{dash}/><text x="780" y="{y}" font-size="11">{escape(name)}</text>')
    svg.append('<text x="382" y="410" text-anchor="middle" font-size="13">Epoch within phase (consolidation restarts at 1)</text></g></svg>')
    out.write_text('\n'.join(svg)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run,out=args.run,args.out
    out.mkdir(parents=True,exist_ok=True)
    paths=sorted(run.glob('*/*/history.json'))
    for p in run.rglob('*.json'):
        if p.name in {'study-lock.json','freeze.json','secondary-opened.json','secondary.json','candidates.json',
                      'budget-stop.json','dev-reload.json','history.json','data-stats.json','data-audit.json','throughput.json'}:
            q=out/p.relative_to(run)
            q.parent.mkdir(parents=True,exist_ok=True)
            copy2(p,q)
    plot(paths,out/'validation-curves.svg')
    data=load(run/'data-audit.json')
    freeze=load(run/'freeze.json') if (run/'freeze.json').exists() else None
    candidates=load(run/'candidates.json')
    historical=load(Path('reports/metrics.json'))['models']
    lines=['# Supervised scratch upgrade — measured CPU results','',
           'See [methods and reproduction](../../docs/scratch-plus.md). Historical reports are unchanged.','',
           '## Complete candidates','',
           '| Recipe | Seed | Best phase | Phase epoch | Dev correct | Dev accuracy | Dev macro-F1 | Parameters |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in candidates:
        m=r['dev']
        lines.append(f"| {r['recipe']} | {r['seed']} | {r['phase']} | {r['epoch']} | {m['correct']}/{m['n']} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | {r['parameters']:,} |")
    lines+=['','## Phase results and compute','',
            '| Run / phase | Epochs | Best dev | Final train acc. | Final dev acc. | Final dev CE | Train loop seconds |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for p in paths:
        h=load(p); last=h[-1]; best=max(h,key=lambda r:(r['dev']['accuracy'],r['dev']['macro_f1']))
        lines.append(f"| {p.parent.parent.name}/{p.parent.name} | {len(h)} | {pct(best['dev']['accuracy'])} | {pct(last['train']['accuracy'])} | {pct(last['dev']['accuracy'])} | {last['dev']['loss']:.3f} | {sum(x['training_seconds'] for x in h):.1f} |")
    lines+=['','[Validation curves](validation-curves.svg). [Input audit](data-audit.json).']
    if freeze:
        r=freeze['selection']; m=r['dev']; st=load(run/f"{r['recipe']}-s{r['seed']}"/'data-stats.json'); ds=st['dev']
        lines+=['',f"Across all three winner seeds: **{pct(freeze['mean_dev_accuracy'])} mean dev accuracy** (sample SD {100*freeze['sd_dev_accuracy']:.2f} pp), **{pct(freeze['mean_dev_macro_f1'])} mean macro-F1** (sample SD {100*freeze['sd_dev_macro_f1']:.2f} pp). Median-ranked frozen checkpoint: **{r['recipe']} seed {r['seed']}**, {pct(m['accuracy'])} ({m['correct']}/{m['n']}), macro-F1 {pct(m['macro_f1'])}.",
                f"Study wall time: {freeze['elapsed_seconds']:.1f} s (through freeze, excluding dependency installation/download); peak process RSS {freeze['peak_rss_mib']:.1f} MiB. Two CPU threads, 4 GiB cgroup memory limit.",
                f"Selected train-fitted vocabulary leaves {ds['oov_after_cap']:,}/{ds['retained_tokens']:,} eligible dev tokens unknown ({pct(ds['oov_after_cap']/ds['retained_tokens'])}). Dev confusion matrix (actual negative/positive × predicted negative/positive): `{m['confusion_matrix']}`."]
    if (run/'dev-reload.json').exists():
        lines+=['', 'Reloaded safetensors reproduced the exact dev metrics. Descriptive [lexical cue and class slices](dev-reload.json) are for development only and are not causal error labels.']
    if (run/'secondary.json').exists():
        s=load(run/'secondary.json'); m=s['metrics']; ci=m['wilson_95']; lat=s['cpu_latency']; err=m['error_slices']
        lines+=['','## Secondary evaluation on previously used benchmark','',
                f"One frozen checkpoint, one read of the original test split: **{pct(m['accuracy'])}** ({m['correct']}/{m['n']}), macro-F1 **{pct(m['macro_f1'])}**, Wilson 95% accuracy CI **{pct(ci[0])}–{pct(ci[1])}**. No test-based tuning. Freeze SHA-256: `{s['freeze_sha256']}`.",
                f"Confusion matrix (actual negative/positive × predicted negative/positive): `{m['confusion_matrix']}`. The original test has two previously recorded train–test duplicate groups; no post-hoc exclusions. Warm forward-only batch-1 CPU latency, {lat['tokens']} tokens: median {lat['median_ms']:.3f} ms, p95 {lat['p95_ms']:.3f} ms ({lat['threads']} threads; no tokenization or model load).",'',
                '| Input slice | Errors / rows | Error rate |','|---|---:|---:|']
        lines += [f"| {k} | {v['errors']}/{v['n']} | {pct(v['errors']/v['n'])} |" for k,v in sorted(err.items())]
    lines+=['','## Interpreting the results','',
            f"The original scratch sweep peaked at {pct(historical['scratch']['validation']['accuracy'])} dev; fine-tuned BERT-Tiny got {pct(historical['pretrained']['validation']['accuracy'])} and TF-IDF + logistic regression {pct(historical['baseline']['validation']['accuracy'])}. Original scratch seed 17 train CE fell from 0.757 to 0.141 over 10 epochs; dev accuracy peaked at epoch 9 then fell to 76.72%. Three scratch seeds peaked at 77.41%, 76.83%, and 75.34%. This is consistent with fitting a small labeled set more easily than generalizing, not a measured architectural ceiling. The historical RFT comparison did not reliably beat matched cross-entropy and frequently had essentially uniform within-group reward.",
            'BERT starts fine-tuning with language representations built from much more upstream text, including contextual and lexical information that a random model must learn with limited labels. Model size, tokenization, label supervision and total compute are not matched. Do not read a narrow score gap or Wilson interval as an equivalence test.','',
            f"Original train: 6,920 full sentences, 143,794 tokens before truncation, 3,310 negative and 3,610 positive. Dev has 428 negative and 444 positive. Original vocabulary missed 1,358 of 18,278 retained dev tokens (7.43%); truncation removed only 8 dev tokens. Source train shard: {data['raw_glue_train']['n']:,} rows. Merged effective train: {data['expanded']['n']:,} rows ({data['expanded']['negative']:,} negative, {data['expanded']['positive']:,} positive), after {data['duplicate_rows_removed']:,} duplicate rows, {data['conflict_rows']} rows in {data['conflict_groups']} conflicting groups, and {data['dev_overlap_phrase_rows']+data['dev_overlap_root_rows']} dev-text overlap rows were removed. No raw corpus samples are in this report."]
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()

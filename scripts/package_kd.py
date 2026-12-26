#!/usr/bin/env python3
"""Produce deterministic KD v1 source/control/student ZIPs from a completed run."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import zipfile

from cpu_sentiment.data import sha256
from cpu_sentiment.kd_cache import ASSETS, REVISION, TEACHER
from cpu_sentiment.scratch_plus import hashes
from cpu_sentiment.util import get_json, put_json

BASE = 'a69418a8fcb81e4a32477b241f2cd8e04977e576'
VERSION = 'v0.4.0'
REPORTS = ('protocol-lock.json','data-audit.json','fit-data.json','cache-summary.json',
           'cache-compute.json','teacher-dev.json','pilot-selection.json','attempts.json',
           'freeze.json','secondary-opened.json','secondary.json','cache-console.log',
           'train-console.log','secondary-console.log','offline-tests.log','environment.txt',
           'machine.txt','offline-bundle-check.log')


def pct(x):
    return f'{x*100:.2f}%'


def pp(x):
    return f'{x*100:+.2f}'


def span(x):
    return f'{pct(x[0])}–{pct(x[1])}'


def report(out, freeze, secondary, attempts):
    path = out/'RESULTS.md'
    teacher = get_json(out/'teacher-dev.json')
    lock = get_json(out/'protocol-lock.json')
    timing = get_json(out/'cache-compute.json')
    d = secondary['paired']['kd_minus_ce']
    low, high = d['paired_row_bootstrap_95']
    if low > 0:
        verdict = 'KD outscored matched CE on this previously used test, with a positive paired row-bootstrap interval.'
    elif high < 0:
        verdict = 'KD reduced accuracy relative to matched CE on this previously used test.'
    else:
        verdict = 'The paired interval crosses or touches zero: these data do not establish a reliable test-set gain over matched CE.'
    n = lock['allocation']['rows']
    total = timing['elapsed_seconds']+freeze['student_elapsed_seconds']+secondary['elapsed_seconds']
    lines = ['# CPU distillation from a pretrained sentiment teacher', '', verdict, '',
             f'The fixed {teacher["parameters"]:,}-parameter teacher reached **{pct(teacher["accuracy"])} dev** '
             f'({teacher["correct"]}/{teacher["n"]}, macro-F1 {teacher["macro_f1"]:.4f}). '
             f'The pinned [upstream card](https://huggingface.co/{TEACHER}/tree/{REVISION}) reports about 91.3% dev. '
             'Our dev split uses the original sentence mirror and inherited raw text representations. '
             'The teacher is already pretrained and SST-2 fine-tuned; the students start with random weights and KD transfers pretrained knowledge.', '',
             f'Expanded training scored and cached **{n:,} train rows**. The student training phases and all checkpoint opportunities '
             'were matched; root consolidation used CE only in both arms.', '', '## Dev screening and replication', '',
             '| Run | α | T | Seed | Best phase / epoch | Dev correct | Dev acc. | Dev macro-F1 | Updates | Update seconds |',
             '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in attempts:
        if r['status']!='complete':
            lines.append(f'| {r["name"]} | {r["alpha"]} | {r["temperature"]} | {r["seed"]} | {r["status"]} | — | — | — | — | — |')
            continue
        dev = r['dev']
        lines.append(f'| {r["name"]} | {r["alpha"]} | {r["temperature"]} | {r["seed"]} | {r["phase"]} / {r["epoch"]} | '
                     f'{dev["correct"]}/{dev["n"]} | {pct(dev["accuracy"])} | {dev["macro_f1"]:.4f} | {r["updates"]:,} | {r["training_seconds"]:.1f} |')
    lines += ['', '[Epoch curves](validation-curves.svg) · [all attempts](attempts.json) · [pre-test freeze](freeze.json).', '']
    for label, key in [('KD','kd'),('CE','ce')]:
        arm = freeze[key]
        selected = arm['selected']
        lines.append(f'- **{label}:** three-seed dev mean {pct(arm["dev_mean"])} (sample SD {arm["dev_sd"]*100:.2f} pp); '
                     f'median-ranked seed **{selected["seed"]}**, {pct(selected["dev"]["accuracy"])} dev, '
                     f'`{selected["phase"]}` epoch {selected["epoch"]}.')
    lines += ['', '## One secondary evaluation on the previously used original test', '',
              f'Freeze SHA-256: `{secondary["freeze_sha256"]}`. The marker was emitted before downloading or loading test files.', '',
              '| Model | Correct | Accuracy | Macro-F1 | Wilson 95% accuracy interval |',
              '|---|---:|---:|---:|---|']
    for label, key in [('KD','kd'),('Matched CE','ce'),('Teacher','teacher')]:
        r = secondary['metrics'][key]
        lines.append(f'| {label} | {r["correct"]}/{r["n"]} | {pct(r["accuracy"])} | {r["macro_f1"]:.4f} | {span(r["wilson_95"])} |')
    lines += ['', '| Paired comparison | Accuracy Δ (pp) | 95% paired bootstrap (pp) | A alone correct | B alone correct |',
              '|---|---:|---|---:|---:|']
    for key, label in [('kd_minus_ce','KD − CE'),('teacher_minus_kd','Teacher − KD'),('teacher_minus_ce','Teacher − CE')]:
        r = secondary['paired'][key]
        lo, hi = r['paired_row_bootstrap_95']
        lines.append(f'| {label} | {pp(r["accuracy_delta"])} | [{pp(lo)}, {pp(hi)}] | {r["a_only_correct"]} | {r["b_only_correct"]} |')
    lines += ['', 'The historical [scratch-plus result](../scratch-plus/RESULTS.md) was 80.29% test (81.42% median dev); '
              'historical fine-tuned [BERT-Tiny](../RESULTS.md) was 81.27% test. Those are descriptive comparisons, '
              'not attribution. The paired comparison to the matched CE student is the estimate of the effect of distillation under this recipe.', '',
              'Intervals condition on the selected checkpoints and treat rows as independent; they omit seed and selection variation. '
              'Dev was used for screening and checkpointing. This is not a fresh independent test. The two previously recorded '
              'original train–test duplicate groups were retained. This procedure does not rule out near-duplicates, shared tree ancestry '
              'or overlap with upstream training material. No post-test changes or tuning were performed.', '',
              '## CPU usage and verification', '',
              f'- Teacher timing probe: {lock["teacher_probe"]["rows"]} train rows in {lock["teacher_probe"]["seconds"]:.3f} s '
              f'({lock["teacher_probe"]["rows"]/lock["teacher_probe"]["seconds"]:.1f} rows/s); '
              f'{lock["allocation"]["projected_teacher_seconds"]:.1f} s projected for the selected training cache.',
              f'- Teacher warmup, probe, train and dev scoring: {timing["teacher_forward_wall_seconds"]:.1f} s; '
              f'teacher stage including input preparation and student timing probe: {timing["elapsed_seconds"]:.1f} s. '
              f'Teacher secondary scoring: {secondary["teacher_seconds"]:.1f} s.',
              f'- Student update loops: {freeze["student_update_seconds"]:.1f} s across {len(attempts)} attempts; '
              f'student stage including dev and freeze: {freeze["student_elapsed_seconds"]:.1f} s.',
              f'- Secondary evaluation: {secondary["elapsed_seconds"]:.1f} s. Total charged wall compute: **{total/60:.2f} min** '
              f'({total:.1f} s), excluding dependency/setup downloads and packaging. '
              f'Peak RSS: {max(timing["peak_rss_mib"],freeze["peak_student_rss_mib"],secondary["peak_rss_mib"]):.1f} MiB. '
              'Two CPU threads; 4 GiB cgroup limit.',
              '- See [offline tests](offline-tests.log), [runtime environment](environment.txt), [machine](machine.txt), '
              'and [reproduction and teacher provenance](../../docs/kd/PROTOCOL.md).', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def curves(out, attempts, freeze):
    # One chart for matched replicas; the JSON histories expose all pilot curves.
    names = {r['name']: arm for arm in ('kd','ce') for r in freeze[arm]['seeds']}
    runs = [(r,get_json(out/'runs'/r['name']/'history.json')) for r in attempts if r['name'] in names]
    floor = min(int(row['dev']['accuracy']*100) for _, h in runs for row in h)
    ceil = max(int(row['dev']['accuracy']*100)+1 for _, h in runs for row in h)
    floor = min(floor,ceil-4)
    W,H = 920,450
    xs = lambda i: 85+i*94
    ys = lambda p: 350-(p-floor)/(ceil-floor)*268
    div = xs(4)+47
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
           '<title id="title">Dev accuracy by epoch for matched KD and CE replicas</title>',
           '<desc id="desc">All paired seeds. The root consolidation starts from each run’s best expanded checkpoint, not necessarily the last epoch.</desc>',
           f'<rect width="{W}" height="{H}" fill="#fbfcfe"/>',
           '<g font-family="system-ui,sans-serif" fill="#132238">',
           '<text x="32" y="34" font-size="24" font-weight="700">Validation accuracy · matched students</text>',
           '<text x="85" y="64" font-size="13">Expanded training</text>',
           f'<text x="{div+16}" y="64" font-size="13">CE-only root consolidation</text>',
           f'<line x1="{div}" y1="74" x2="{div}" y2="350" stroke="#8c9cae" stroke-dasharray="4 5"/>']
    for p in range(floor,ceil+1, max(1,(ceil-floor)//6)):
        y = ys(p)
        svg += [f'<line x1="78" y1="{y}" x2="845" y2="{y}" stroke="#dce3eb"/>',
                f'<text x="70" y="{y+4}" text-anchor="end" font-size="12">{p}%</text>']
    for i in range(9):
        svg.append(f'<text x="{xs(i)}" y="375" text-anchor="middle" font-size="12">{i+1 if i<5 else i-4}</text>')
    for r,h in runs:
        arm = names[r['name']]
        color = '#077a64' if arm=='kd' else '#8b4ad0'
        dash = {17:'none',29:'9 4',43:'2 4'}[r['seed']]
        for start,end in [(0,5),(5,9)]:
            points = ' '.join(f'{xs(i)},{ys(h[i]["dev"]["accuracy"]*100):.2f}' for i in range(start,end))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
    svg += ['<text x="85" y="416" font-size="13"><tspan fill="#077a64">KD</tspan> · '
            '<tspan fill="#8b4ad0">CE</tspan>  |  Seed 17 solid · seed 29 dashed · seed 43 dotted</text>', '</g></svg>']
    (out/'validation-curves.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')


def zip_paths(dest, pairs):
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name, path in sorted(pairs):
            zi = zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
            zi.external_attr = ((0o100755 if path.stat().st_mode & 0o111 else 0o100644) << 16)
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi,path.read_bytes())


def source_files(root):
    top = ('.gitignore','LICENSE','README.md','pyproject.toml','requirements.txt','requirements-scratch-plus.txt')
    yield from (root/n for n in top)
    for dirname in ('.github','configs','docs','reports','scripts','src','tests'):
        for file in (root/dirname).rglob('*'):
            if file.is_file() and not file.is_symlink() and file.suffix in {
                '.md','.txt','.log','.sh','.py','.svg','.json','.yml','.yaml'} and '__pycache__' not in file.parts:
                yield file


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--report-only',action='store_true')
    a = p.parse_args()
    root, run, release = a.repo, a.run, a.release
    out = root/'reports'/'kd'
    out.mkdir(parents=True,exist_ok=True)
    for name in REPORTS:
        if (run/name).exists():
            shutil.copyfile(run/name,out/name)
    for path in (run/'runs').glob('*/history.json'):
        rel = path.relative_to(run)
        (out/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,out/rel)
    freeze, secondary, attempts = (get_json(out/n) for n in ('freeze.json','secondary.json','attempts.json'))
    if sha256(out/'freeze.json') != secondary['freeze_sha256'] or freeze['hashed_reports']['attempts.json'] != sha256(out/'attempts.json'):
        raise ValueError('Report no longer matches freeze')
    put_json(out/'teacher-provenance.json',dict(model=TEACHER,revision=REVISION,assets_sha256=ASSETS,
             license='Apache-2.0',source_repo_base=BASE,teacher_files_in_handoff=False))
    report(out,freeze,secondary,attempts)
    curves(out,attempts,freeze)
    if a.report_only:
        return
    release.mkdir(parents=True,exist_ok=True)
    final = []
    for arm in ('kd','ce'):
        bundle = run/freeze[arm]['selected']['bundle']
        if hashes(bundle)!=freeze[arm]['bundle_sha256']:
            raise ValueError(f'Frozen {arm} bundle changed')
        home = f'cpu-sentiment-{arm}-{VERSION}'
        inputs = {p.name:p for p in bundle.iterdir()}
        inputs.update({name:out/name for name in ('freeze.json','secondary.json','RESULTS.md','teacher-provenance.json')})
        inputs.update({'MODEL_CARD.md':root/'docs/kd/MODEL_CARD.md','PROTOCOL.md':root/'docs/kd/PROTOCOL.md',
                       'DATA_CARD.md':root/'docs/DATA_CARD.md','APACHE-2.0.txt':root/'docs/kd/APACHE-2.0.txt',
                       'README.md':root/'docs/kd/RELEASE.md','REPO-CODE-LICENSE.txt':root/'LICENSE'})
        dest = release/(home+'.zip')
        zip_paths(dest,[(f'{home}/{name}',path) for name,path in inputs.items()])
        final.append(dest)
    home = f'cpu-sentiment-lab-{VERSION}-source'
    dest = release/(home+'.zip')
    zip_paths(dest,[(f'{home}/{p.relative_to(root).as_posix()}',p) for p in source_files(root)])
    final.append(dest)
    (release/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in sorted(final)),encoding='utf-8')


if __name__=='__main__':
    main()

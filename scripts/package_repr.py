#!/usr/bin/env python3
"""Package representation study, with all logs and no corpus/teacher/cache weights."""
from argparse import ArgumentParser
import html
from pathlib import Path
import shutil

from cpu_sentiment.data import sha256
from cpu_sentiment.repr_aux import REV as IMDB_REV, SHA256 as IMDB_SHA
from cpu_sentiment.scratch_plus import hashes
from cpu_sentiment.util import get_json,put_json
from package_kd import source_files,zip_paths

VERSION='v0.5.0'
BASE='e03c313d48a6399d75e97e18b42798b2d028ea22'
LOGS=('feature-lock.json','teacher-throughput.json','features.json','study-lock.json','attempts.json','aux-decision.json',
      'aux-features.json','dev.json','freeze.json','secondary-opened.json','secondary.json','features-console.log',
      'training-console.log','offline-tests.log','secondary-console.log','environment.txt','machine.txt','legacy-chat.log','interruption.json','resume-console.log','amendment.json','amendment-code-lock.json',
      'amendment-decision.json','amendment-attempts.json','amendment-dev.json','amendment-console.log',
      'deployment-protocol.json','deployment-code-lock.json','deployment-console.log','refinement-protocol.json',
      'refinement-code-lock.json','refinement-decision.json','refinement-attempts.json','refinement-dev.json',
      'refinement-console.log','refinement-freeze-console.log','pre-test-audit.log')


def pct(x):return f'{x*100:.2f}%'


def pp(x):return f'{x*100:+.2f}'


def draw(out,attempts):
    history=[]
    for a in attempts:
        stem=a['name']+'-interrupted' if a['status']=='interrupted' else a['name']
        p=out/'runs'/stem/'history.json'
        if p.exists() and (h:=get_json(p)):history.append((a,h))
    lo=min(r['internal']['accuracy'] for _,h in history for r in h)*100
    hi=max(r['internal']['accuracy'] for _,h in history for r in h)*100
    lo=int(lo); hi=max(int(hi)+1,lo+1)
    xmax=max(len(h) for _,h in history)
    X=lambda k:75+k*795/max(xmax-1,1)
    Y=lambda p:362-(p-lo)*278/(hi-lo)
    rows=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 515" role="img"><title>Internal SST-train validation</title>',
          '<rect width="940" height="515" fill="#fbfcfe"/>','<g fill="#152133" font-family="system-ui,sans-serif">',
          '<text x="25" y="35" font-size="25" font-weight="700">Internal validation · CPU representation study</text>',
          '<text x="25" y="60" font-size="13">All available checkpoints; root stages restart from each run’s selected upstream snapshot</text>']
    for p in range(lo,hi+1,max(1,(hi-lo)//6)):
        rows += [f'<line x1="75" x2="878" y1="{Y(p)}" y2="{Y(p)}" stroke="#d7e0ec"/>',
                 f'<text x="65" y="{Y(p)+4}" text-anchor="end" font-size="12">{p}%</text>']
    for i in range(xmax):rows.append(f'<text x="{X(i)}" y="385" text-anchor="middle" font-size="12">{i+1}</text>')
    colors={'feature':'#08796b','ce':'#7851b4','logit':'#c05914','sst-replay':'#397ae8','imdb-transfer':'#ad1b57',
            'cosine-refine':'#35464a','centered-refine':'#bd5832'}
    for i,(a,rs) in enumerate(history):
        col=colors[a['arm']]; dash='6 4' if a['seed']!=17 else 'none'
        points=' '.join(f'{X(j):.2f},{Y(r["internal"]["accuracy"]*100):.2f}' for j,r in enumerate(rs))
        rows.append(f'<polyline points="{points}" stroke="{col}" stroke-dasharray="{dash}" stroke-width="2.6" fill="none"/>')
        for j,r in enumerate(rs):
            shape=3.5 if j and r['phase']!=rs[j-1]['phase'] else 2.0
            rows.append(f'<circle cx="{X(j):.2f}" cy="{Y(r["internal"]["accuracy"]*100):.2f}" r="{shape}" fill="{col}"/>')
        lx=75+(i%3)*265; ly=420+(i//3)*24
        rows.append(f'<text x="{lx}" y="{ly}" fill="{col}" font-size="14">{html.escape(a["name"])}</text>')
    rows+=['</g></svg>']; (out/'internal-curves.svg').write_text('\n'.join(rows)+'\n')


def report(out):
    f,s,d,a,p,fe,aux=(get_json(out/n) for n in ('freeze.json','secondary.json','dev.json','attempts.json',
                         'study-lock.json','features.json','aux-decision.json'))
    th=get_json(out/'teacher-throughput.json')
    if (out/'amendment-attempts.json').exists():
        a+=get_json(out/'amendment-attempts.json')
        d.update(get_json(out/'amendment-dev.json'))
    if (out/'refinement-attempts.json').exists():
        a+=get_json(out/'refinement-attempts.json')
        d.update(get_json(out/'refinement-dev.json'))
    best=f.get('deployment',{}).get('evaluated_as','feature')
    feature=s['metrics']['feature']; old=s['paired']['feature_minus_ce']
    low,high=old['paired_row_bootstrap_95']
    primary='improved' if low>0 else ('decreased' if high<0 else 'did not establish an improvement in')
    selected_name=f['primary'][best]['record']['name']
    feat_name=f['primary']['feature']['record']['name']
    score=s['metrics'][best]
    amended=f.get('amendment_elapsed_seconds',0)
    refine=f.get('refinement_elapsed_seconds',0)+f.get('refinement_finalize_seconds',0)
    total=f['elapsed_seconds']+fe['elapsed_seconds']+s['elapsed_seconds']+amended+f.get('deployment_freeze_seconds',0)+refine
    train_total=sum(r.get('training_seconds',0) for r in a)
    rr=[f'# CPU representation transfer — measured results', '',
        f'**Pre-test selected deployment student on the previously used test:** `{selected_name}`, **{pct(score["accuracy"])}** '
        f'({score["correct"]}/{score["n"]}); 90% goal {"reached on this benchmark" if score["accuracy"]>=.9 else "not reached"}. '
        'Checkpoint selection used SST dev before test; this is a secondary evaluation, not fresh validation.', '',
        f'The primary random-init representation student `{feat_name}` scored **{pct(feature["accuracy"])}**. '
        f'Representation distillation {primary} test accuracy against matched CE: '
        f'**{pp(old["accuracy_delta"])} pp**, paired 95% interval **[{pp(low)}, {pp(high)}] pp**.', '',
        '## Every attempted run', '',
        '| Run | Status | Best phase / epoch | Internal acc. | SST dev acc. | Dev CE | Updates | Fit seconds |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in a:
        if r['status']!='complete':
            rr.append(f'| {r["name"]} | {r["status"]} | — | — | — | — | — | — |')
            continue
        dev=d[r['name']]
        rr.append(f'| {r["name"]} | Complete | {r["phase"]} / {r["epoch"]} | {pct(r["internal"]["accuracy"])} | '
                  f'{pct(dev["accuracy"])} | {dev["loss"]:.3f} | {r["updates"]:,} | {r["training_seconds"]:.1f} |')
    rr+=['','[Complete attempts](attempts.json) · [Internal validation curves](internal-curves.svg) · [SST dev metrics](dev.json).','',
         f'Each primary arm had {p["allocation"]["expanded_epochs"]} expanded epochs and {p["allocation"]["root_epochs"]} root epochs. '
         f'The feature cache covered {fe["cache_rows"]:,} train rows ({fe["expanded_rows"]:,} expanded + {fe["added_root_only_rows"]} root-only); '
         f'{fe["root_rows"]:,} train roots were available for consolidation and {fe["internal_rows"]:,} separate train roots for internal selection. '
         'Seed 17 is the predefined primary matched cohort. Seed 29 is an independent replication; its checkpoints were eligible for the separate best-dev deployment selection but not for the seed-17 attribution comparison.', '',
         f'Optional auxiliary continuation eligible: **{aux["eligible"]}**. Estimated {aux["projected_seconds"]:.1f} s, '
         f'{aux["remaining_seconds"]:.1f} s available at gate; rule requires below {pct(aux["rule"]["enabled_if_internal_below"])} '
         f'internal accuracy and at least {aux["rule"]["minimum_remaining_seconds"]} s (or a larger measured estimate).', '']
    if 'deployment' in f:
        deploy=f['deployment']; arm=deploy['evaluated_as']; score=s['metrics'][arm]
        rr+=['## Separately selected deployment candidate','',f'`{deploy["record"]["name"]}` was selected before test by best SST dev accuracy '
             f'({pct(deploy["dev"]["accuracy"])}), then macro-F1, then immutable run name, among internally selected completed '
             f'checkpoints. Its pre-frozen test evaluation (`{arm}`) was **{pct(score["accuracy"])}** ({score["correct"]}/{score["n"]}). '
             'This deployment selection carries added dev selection optimism and does not change the seed-17 primary comparison. '
             'See the [pre-dev deployment rule](deployment-protocol.json).','']
    if (out/'amendment-decision.json').exists():
        m=get_json(out/'amendment-decision.json'); auth=get_json(out/'amendment.json')
        rr += [f'A [timestamped pre-dev amendment](amendment.json) at {auth["amended_at_utc"]} acknowledged that the internal roots came from the teacher’s upstream SST training distribution. '
               f'The exploratory replacement gate used the best actual core SST dev result: {pct(m["core_max_dev_accuracy"])} (`{m["core_max_dev_run"]}`). '
               f'Eligible: **{m["eligible"]}**, with {m["remaining_seconds"]:.1f} s remaining and {m["projected_seconds"]:.1f} s projected. '
               f'Continuation advanced to test: **{m.get("continuation_advanced","none")}**. No core run, code, selected checkpoint or core metrics were replaced.','']
        if 'failure' in m: rr += ['Amended continuation stopped: '+m['failure'],'']
    if (out/'aux-features.json').exists():
        auxf=get_json(out/'aux-features.json'); rr += [f'IMDb branch used {auxf["rows"]:,} unlabeled, exact-deduplicated '
             f'movie review snippets from the pinned unsupervised file (feature preparation {auxf["elapsed_seconds"]:.1f} s).', '']
    if 'failure' in aux:rr+=['Auxiliary attempt stopped: '+aux['failure'],'']
    if (out/'refinement-decision.json').exists():
        z=get_json(out/'refinement-decision.json'); q=z.get('diagnostic')
        rr += ['## Exploratory train-only feature diagnostic','',
               f'The [post-core-dev protocol](refinement-protocol.json) reserved one bounded matched refinement, with a train-only diagnostic gate. '
               f'{z["remaining_seconds"]:.1f} s remained after the IMDb comparison; the matched refinement was projected at '
               f'{z["projected_refinement_seconds"]:.1f} s, excluding the final test reserve. Eligible: **{z["eligible"]}**.','']
        if q:
            rr += [f'On {q["comparison_rows"]:,} separately sampled training rows, weighted cosine loss was '
                   f'**{q["constant_weighted_cosine_loss"]:.4f}** for a per-layer constant mean and '
                   f'**{q["trained_head_weighted_cosine_loss"]:.4f}** for the trained feature heads. '
                   f'The mean was fit on {q["calibration_rows"]:,} disjoint train rows. Per-layer numbers '
                   'are in [the diagnostic record](refinement-decision.json).','']
        if z.get('skipped_because'):rr+=['Refinement skipped: '+z['skipped_because']+'.','']
        if z.get('failure'):rr+=['Refinement stopped: '+z['failure'],'']
    rr += ['## Frozen secondary evaluation', '',f'Freeze SHA-256: `{s["freeze_sha256"]}`.', '',
           '| Frozen arm | Correct | Accuracy | Macro F1 | Wilson 95% accuracy interval |','|---|---:|---:|---:|---|']
    for arm,m in s['metrics'].items():
        low,high=m['wilson_95']; rr.append(f'| {arm} | {m["correct"]}/{m["n"]} | {pct(m["accuracy"])} | '
                        f'{m["macro_f1"]:.4f} | {pct(low)}–{pct(high)} |')
    rr+=['','| Contrast | Difference (pp) | 95% paired bootstrap (pp) | A alone correct | B alone correct |',
         '|---|---:|---:|---:|---:|']
    for key,v in s['paired'].items():
        low,high=v['paired_row_bootstrap_95']; rr.append(f'| {key.replace("_minus_"," − ")} | {pp(v["accuracy_delta"])} | '
                     f'[{pp(low)}, {pp(high)}] | {v["a_only_correct"]} | {v["b_only_correct"]} |')
    rr+=['','Earlier KD student **79.96%**, matched scratch **80.29%**; same teacher historical **90.94% dev / 92.26% test**. '
         'These are historical rather than paired comparisons for this stage. No teacher reevaluation or post-test tuning. '
         'This is a repeatedly used split and retains two previously documented original train–test duplicate groups. '
         'Different architectures and training membership prevent attribution to a single design choice across stages. '
         'Intervals condition on the selected checkpoint and treat rows as independent; near-duplicates and upstream '
         'teacher exposure were not ruled out.','', '## Timing and checks', '',
         f'- Teacher probe: {th["rows"]} rows in {th["seconds"]:.3f} s; projected {th["projected_seconds"]:.1f} s.',
         f'- Base teacher feature preparation: {fe["elapsed_seconds"]:.1f} s wall (shards {fe["teacher_shard_seconds"]:.1f} s); '
         f'{fe["target_bytes"]/1024**2:.1f} MiB on disk, mapped on demand.',
         f'- Student update loops across core and continuation runs: {train_total:.1f} s. Core training/selection/freeze wall: {f["elapsed_seconds"]:.1f} s '
         '(includes student throughput check, validation and reload). '
         f'Amended decision/training/freeze: {amended:.1f} s, including any auxiliary cache. Optional diagnostic/refinement/freeze: {refine:.1f} s.',
         f'- Secondary evaluation: {s["elapsed_seconds"]:.1f} s. Total stage runtime: **{total/60:.2f} minutes** '
         f'({total:.1f}s); peak process RSS {max(s["rss_mib"],f["rss_mib"],fe["rss_mib"],f.get("amendment_rss_mib",0)):.1f} MiB. CPU only, two threads, 4 GiB.',
         '- [Offline tests](offline-tests.log) · [Detailed protocol](../../docs/repr/PROTOCOL.md) · [Model card](../../docs/repr/MODEL_CARD.md).','']
    if (out/'interruption.json').exists():
        interrupt=get_json(out/'interruption.json')
        rr += ['The background process ended at a session boundary before CE seed 29 completed an epoch or saved a checkpoint. '
               'Only that unfinished replication was restarted from the same random seed and locked schedule; the four completed runs were not rerun. '
               f'The budget carries a conservative **{interrupt["charged_core_wall_seconds"]:.0f} s** charge for pre-resume core wall time, '
               'including the interruption gap. See [interruption record](interruption.json).','']
    (out/'RESULTS.md').write_text('\n'.join(rr),encoding='utf-8')
    draw(out,a)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True); p.add_argument('--release',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path('.')); p.add_argument('--report-only',action='store_true')
    a=p.parse_args(); repo,run,release=a.repo,a.run,a.release
    out=repo/'reports'/'repr'; out.mkdir(parents=True,exist_ok=True)
    for n in LOGS:
        if (run/n).is_file():shutil.copyfile(run/n,out/n)
    for entry in (run/'runs').glob('*/history.json'):
        path=out/entry.relative_to(run); path.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(entry,path)
    if (run/'evaluation-freeze.json').exists():
        shutil.copyfile(run/'freeze.json',out/'core-freeze.json')
        shutil.copyfile(run/'evaluation-freeze.json',out/'freeze.json')
    if (run/'deployment-freeze.json').exists():
        shutil.copyfile(run/'evaluation-freeze.json',out/'amendment-freeze.json')
        shutil.copyfile(run/'deployment-freeze.json',out/'freeze.json')
    if (run/'refinement-freeze.json').exists():
        shutil.copyfile(run/'deployment-freeze.json',out/'prior-deployment-freeze.json')
        shutil.copyfile(run/'refinement-freeze.json',out/'freeze.json')
    f,s=get_json(out/'freeze.json'),get_json(out/'secondary.json')
    if 'refinement_reports' in f:
        assert sha256(out/'prior-deployment-freeze.json')==f['prior_deployment_freeze_sha256']
        for n,h in f['refinement_reports'].items():assert sha256(out/n)==h,n
    if 'deployment' in f:
        assert sha256(out/'amendment-freeze.json')==f['amendment_evaluation_freeze_sha256']
        assert sha256(out/'deployment-protocol.json')==f['deployment_protocol_sha256']
        assert sha256(out/'deployment-code-lock.json')==f['deployment_code_lock_sha256']
    if 'core_freeze_sha256' in f:
        assert sha256(out/'core-freeze.json')==f['core_freeze_sha256']
        for n,h in f['amendment_reports'].items():assert sha256(out/n)==h,n
    assert sha256(out/'freeze.json')==s['freeze_sha256']
    for n,h in f['hashed_reports'].items():assert sha256(out/n)==h,n
    report(out)
    if a.report_only:return
    release.mkdir(parents=True,exist_ok=True)
    archives=[]
    for arm,r in f['primary'].items():
        b=run/r['record']['bundle']; assert hashes(b)==r['bundle_sha256']
        prefix=f'cpu-sentiment-repr-{arm}-{VERSION}'
        paths={p.name:p for p in b.iterdir()}
        paths.update({n:out/n for n in ('freeze.json','secondary.json','RESULTS.md','dev.json')})
        paths.update({'MODEL_CARD.md':repo/'docs/repr/MODEL_CARD.md','PROTOCOL.md':repo/'docs/repr/PROTOCOL.md',
                      'APACHE-2.0.txt':repo/'docs/kd/APACHE-2.0.txt','CODE_LICENSE.txt':repo/'LICENSE'})
        dst=release/(prefix+'.zip'); zip_paths(dst,[(f'{prefix}/{n}',path) for n,path in paths.items()]); archives.append(dst)
    prefix=f'cpu-sentiment-lab-{VERSION}-source'; dst=release/(prefix+'.zip')
    zip_paths(dst,[(f'{prefix}/{path.relative_to(repo).as_posix()}',path) for path in source_files(repo)]); archives.append(dst)
    (release/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in sorted(archives)))


if __name__=='__main__':main()

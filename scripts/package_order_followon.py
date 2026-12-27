#!/usr/bin/env python3
"""Additive SST development research: source and new independently nominated bundles."""
import argparse
from pathlib import Path
import statistics as st
from package_kd import zip_paths
from cpu_sentiment.data import sha256
from cpu_sentiment.scratch_plus import hashes
from cpu_sentiment.util import get_json


def pct(a):return f'{a*100:.2f}%'


def ci(c):return f"{c['mean_pp']:+.2f} pp [{c['low_pp']:+.2f}, {c['high_pp']:+.2f}]"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('order','probe','hardteach','weight-path','release'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cad',type=Path,help='Optional completed CAD run or recorded training-only infeasibility')
    a=p.parse_args();a.release.mkdir(parents=True,exist_ok=True)
    o=get_json(a.order/'report.json'); oa=get_json(a.order/'audit.json'); of=get_json(a.order/'freeze.json'); pr=get_json(a.probe/'report.json')
    h=get_json(a.hardteach/'report.json'); ha=get_json(a.hardteach/'audit.json'); hf=get_json(a.hardteach/'freeze.json')
    w=get_json(a.weight_path/'report.json'); wf=get_json(a.weight_path/'freeze.json')
    assert pr['freeze_sha256']==sha256(a.order/'freeze.json') and of['nomination']==o['nomination']
    assert h['nomination']==hf['nomination'] and w['freeze_sha256']==sha256(a.weight_path/'freeze.json')
    lines=['# SST local-context, hard-example selection and shared-lineage weight path','',
           'Additive research-only supplement based on merged PR #14 (`70796dd…`). Historical results preserved. No original SST test, IMDb test, Yelp test, or new human-labelled test was opened in these runs. No default or production promotion. The original SST development set and historical train-internal roots have been reused repeatedly. All comparisons condition on previously screened starting weights. The 100% goal is not reached, and neither dev nor an authored diagnostic establishes population accuracy.', '',
           '## Direction in a size-matched local adapter','',
           f'{oa["tree"]["pairs"]:,} verified gold parent/child polarity pairs, {oa["roots"]:,} available train roots, {oa["internal"]} historical train-internal roots, {o["initial"]["overall"]["n"]} original dev. Same order-aware Transformer backbone, starting confidence checkpoint, replay schedule, pair oversight, and anchor loss. The symmetric adapter loses the sign of the local neighbor contrast, not positional information elsewhere in the model.', '',
           '| Arm | Seed | Parameter count | SST dev | Dev negation | Dev contrast | Arm fit wall s |','|---|---:|---:|---:|---:|---:|---:|']
    for k,arms in o['arms'].items():
        for r in arms:
            s=r['slices'];lines.append(f'| {k} | {r["seed"]} | {r["params"]:,} | {pct(s["overall"]["accuracy"])} ({s["overall"]["correct"]}/{s["overall"]["n"]}) | {s["negation"]["correct"]}/{s["negation"]["n"]} | {s["contrast"]["correct"]}/{s["contrast"]["n"]} | {r["seconds"]:.1f} |')
    lines+=['','Mean over seeds: '+', '.join(f'**{k} {pct(st.mean(x["slices"]["overall"]["accuracy"] for x in arms))}**' for k,arms in o['arms'].items())+'.',
            f'Starting checkpoint SST dev: **{pct(o["initial"]["overall"]["accuracy"])}**. Nominee locked before dev: **{o["nomination"]["arm"]} seed {o["nomination"]["seed"]}** (train-internal only).','',
            '| Paired contrast | Overall pp [95% interval] | Negation | Contrast |','|---|---:|---:|---:|']
    for k,r in o['contrasts'].items():lines.append(f'| {k} | {ci(r["overall"])} | {ci(r["negation"])} | {ci(r["contrast"])} |')
    lines+=['','These seed-and-normalized-text-group bootstrap intervals are descriptive only. Overlapping dev slices are not exact order-ground-truth classes. Runtime is per arm/checkpointed fitting, not total service latency.','','## Authored same-word-multiset scope probe','',
            'Unseen synthetic strings, no corpus examples. Frozen incumbent versus pre-dev nominee only. Both labels must be right for pair correctness; orientation is whether the positive member has the higher positive margin. Repeated templates/adjectives limit inference; not independent human annotation and not a nomination input.','',
            '| Model | Both labels right | Individual labels right | Orientation right |','|---|---:|---:|---:|']
    for k,v in pr['metrics'].items():
        r=v['overall'];n=r['pairs'];lines.append(f'| {k} | {r["both_correct"]}/{n} | {r["single_correct"]}/{2*n} | {r["orientation_correct"]}/{n} |')
    lines+=['','## Confident teacher, difficult student (separate intervention)','',
            f'{ha["per_arm"]:,} rows per arm from existing train-only cached movie sentences; {ha["overlap"]:,} shared. Exact quotas by polarity, length, teacher confidence bin, negation/contrast flag, and previous confidence exposure. Random selection vs lowest teacher-sign-aligned learner margin. Initial aligned mean margins {ha["mean_signed_base_margin"][0]:.3f} (random) and {ha["mean_signed_base_margin"][1]:.3f} (disagreement); teacher/student hard sign disagreements {ha["disagreement_count"][0]} and {ha["disagreement_count"][1]}. Teacher disagreement can be teacher error.','',
            '| Arm | Seed | SST dev | Dev CE | Arm fit wall s |','|---|---:|---:|---:|---:|']
    for k,arms in h['arms'].items():
        for x in arms:
            d=x['dev']; lines.append(f'| {k} | {x["seed"]} | {pct(d["accuracy"])} ({d["correct"]}/{d["n"]}) | {d["ce"]:.4f} | {x["seconds"]:.1f} |')
    lines+=['',f"Matched disagreement minus random: **{ci(h['contrasts']['disagreement_minus_random'])}** over the same dev set. Pre-dev nominee: **{h['nomination']['arm']} seed {h['nomination']['seed']}**.",'',
            '## Cost-light shared-lineage weight interpolation','',
            'Fixed convex path between the deployed and confidence-selection students, which descend from the same feature-student weights. Not an ensemble. Nomination based on train-internal only; dev reported for endpoints and that nominee (deduplicated).', '',
            '| Weight on confidence student | SST dev | Dev CE |','|---|---:|---:|']
    for x in w['dev']:
        s=x['slices']['overall'];lines.append(f'| {x["alpha"]:.2f} | {pct(s["accuracy"])} ({s["correct"]}/{s["n"]}) | {s["ce"]:.4f} |')
    lines+=['',f"Frozen nominee alpha: **{w['nomination']['alpha']:.2f}**.",'']
    hard_recovery=a.hardteach/'serialization-failure-lock.json'
    if hard_recovery.exists():
        lines+=['The initial sampling driver hit NumPy CSV-summary-to-JSON serialization before any optimizer updates. It was restarted after converting the margin-bin counter to a Python integer; verified cached student margins were reused, and no completed arm was repeated. The original lock and failure log are preserved.','']
    coll=a.order/'train-token-collisions.json'
    if coll.exists():
        lc=get_json(coll)['views']['expanded-training']
        lines+=['', 'Train-only token-collision audit: '+f'{lc["ordered"]["conflicting_groups"]} conflict groups with ordered tokens and {lc["bag"]["conflicting_groups"]} with token multisets over {lc["bag"]["total_rows"]:,} expanded-train rows. These are empirical training conflicts, not population bounds.']
    cad_bundle=None
    if a.cad is not None:
        ca=get_json(a.cad/'audit.json')
        lines+=['## Natural counterfactual train edits, weak sentence targets','',
                f'{ca["train_doc_pairs"]:,} published paired training documents, {ca["provisional_sentence_pairs"]:,} one-to-one changed-sentence proposals; {ca["selected_pairs"]:,} groups survive exact provenance, overlap exclusion and the local teacher gate. The human edits label document directions; inferred sentence labels are weak and not a gold test.','']
        if (a.cad/'insufficient.json').exists():
            lines+=['Training feasibility rule failed; no CAD student trained and no dev score collected.','']
        else:
            cd=get_json(a.cad/'report.json');cf=get_json(a.cad/'freeze.json')
            if cd['nomination']!=cf['nomination']:raise ValueError('CAD nomination changed')
            lines+=['| Arm | Seed | SST dev | Negation | Contrast |','|---|---:|---:|---:|---:|']
            for k,arms in cd['arms'].items():
                for r in arms:
                    x=r['slices'];lines.append(f'| {k} | {r["seed"]} | {pct(x["overall"]["accuracy"])} | {x["negation"]["correct"]}/{x["negation"]["n"]} | {x["contrast"]["correct"]}/{x["contrast"]["n"]} |')
            q=cd['nomination']
            lines+=['',f'Authentic pairing minus shuffled: {ci(cd["authentic_minus_shuffled"]["overall"])}. Pre-dev nominee: **{q["arm"]} seed {q["seed"]}**.','']
            cad_bundle=('cad',a.cad,a.cad/f"{q['arm']}-{q['seed']}"/'bundle',cf)
    lines+=['## Handoff','',
            'See `docs/research/` for exact commands and independent-source audit. Source supplement is additive to existing main; the new bundle kind is supported by the supplemented offline CLI. No data, original held-out rows, raw predictions, optimizer state, or credentials are distributed. No GitHub writes.']
    rpath=a.release/'RESULTS.md';rpath.write_text('\n'.join(lines)+'\n')
    add={'reports/local-order/RESULTS.md':rpath,'LICENSE':Path('LICENSE')}
    if (a.order/'train-token-collisions.json').exists():
        add['reports/local-order/train-token-collisions.json']=a.order/'train-token-collisions.json'
    if hard_recovery.exists():add['reports/hardteach/serialization-failure-lock.json']=hard_recovery
    for name,path,files in [
          ('local-order',a.order,['audit.json','lock.json','freeze.json','dev-opened.json','report.json','offline-tests.log']),
          ('local-order/synthetic',a.probe,['lock.json','report.json']),
          ('hardteach',a.hardteach,['audit.json','lock.json','freeze.json','dev-opened.json','report.json']),
          ('weight-path',a.weight_path,['freeze.json','dev-opened.json','report.json'])]:
        for n in files:add[f'reports/{name}/{n}']=path/n
    for filename in ['sst-local-order-console.log','sst-synthetic-scope-probe-console.log','sst-hardteach-console.log','sst-weight-path-console.log']:
        add[f'reports/local-order/{filename}']=a.order.parent/filename
    for name in ['docs/research/SST_LOCAL_ORDER.md','docs/research/SST_LOCAL_ORDER_PROVENANCE.md','docs/research/SST_DISAGREEMENT_SAMPLING.md',
                 'docs/research/SST_WEIGHT_PATH.md','configs/research-sst-local-order-v1.json','configs/research-sst-hardteach-v1.json',
                 'configs/research-sst-weight-path-v1.json','src/cpu_sentiment/model.py','src/cpu_sentiment/local_order_model.py',
                 'src/cpu_sentiment/research_local_order.py','src/cpu_sentiment/research_scope_probe.py','src/cpu_sentiment/research_hardteach.py',
                 'src/cpu_sentiment/research_weight_path.py','tests/test_local_order.py','tests/test_scope_probe.py','tests/test_hardteach.py',
                 'tests/test_weight_path.py','scripts/package_order_followon.py','scripts/run_local_order_dev.sh',
                 'scripts/verify_order_followon.sh','src/cpu_sentiment/research_order_collisions.py']:
        add[name]=Path(name)
    if a.cad is not None:
        for n in ('lock.json','audit.json','console.log','teacher-margin.json','freeze.json','dev-opened.json','report.json','insufficient.json','offline-tests.log'):
            if (a.cad/n).exists():add[f'reports/cad/{n}']=a.cad/n
        for n in ('src/cpu_sentiment/research_cad.py','src/cpu_sentiment/research_cad_extract.py','docs/research/SST_COUNTERFACTUAL_TRAIN.md',
                  'tests/test_research_cad.py','configs/research-sst-cad-v1.json','scripts/run_sst_cad_dev.sh'):
            add[n]=Path(n)
    if not all(p.is_file() for p in add.values()):raise ValueError('Incomplete supplement')
    src=a.release/'sst-local-context-dev-source.zip';zip_paths(src,[(f'sst-local-context/{n}',p) for n,p in add.items()]); files=[src]
    bundles=[('local-order',a.order,a.order/f"{o['nomination']['arm']}-{o['nomination']['seed']}"/'bundle',of),
             ('hardteach',a.hardteach,a.hardteach/f"{h['nomination']['arm']}-{h['nomination']['seed']}"/'bundle',hf)]
    # An endpoint is an already distributed student, not another deployable model.
    if 0.0 < w['nomination']['alpha'] < 1.0:
        bundles.append(('weight-path',a.weight_path,a.weight_path/'bundle',wf))
    if cad_bundle is not None:
        bundles.append(cad_bundle)
    for name,root,folder,fr in bundles:
        expected=(fr['bundle_sha256'] if name=='weight-path' else next(x['bundle_sha256'] for x in fr['arms'] if x['arm']==fr['nomination']['arm'] and x['seed']==fr['nomination']['seed']))
        if hashes(folder)!=expected:raise ValueError('Frozen model changed')
        model={p.name:p for p in folder.iterdir()};model.update({'RESULTS.md':rpath,'TOKENIZER_APACHE-2.0.txt':Path('docs/kd/APACHE-2.0.txt'),'freeze.json':root/'freeze.json'})
        b=a.release/f'sst-{name}-dev-model.zip';zip_paths(b,[(f'sst-{name}-dev-model/{n}',p) for n,p in model.items()]);files.append(b)
    (a.release/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in sorted(files)))


if __name__=='__main__':main()

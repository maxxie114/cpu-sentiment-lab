#!/usr/bin/env python3
"""Checksummed SST dev-only release supplement after the merged v0.6.0 cycle."""
import argparse
from pathlib import Path
from package_kd import zip_paths
from cpu_sentiment.data import sha256
from cpu_sentiment.scratch_plus import hashes
from cpu_sentiment.util import get_json


def pct(x): return f'{100*x:.2f}%'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pretext','confidence','release'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--tree-pair',type=Path)
    a=p.parse_args(); a.release.mkdir(parents=True,exist_ok=True); pre=get_json(a.pretext/'report.json'); c=get_json(a.confidence/'report.json'); diag=get_json(a.pretext/'sst-dev-slices.json')
    fit=pre['pretext_input'] 
    rows=['# SST Transformer research follow-on: confidence selection and unlabeled pretraining','',
          'This additive supplement is delivered against merged PR #13 of `sentiment-transformer-experiment`; the pretraining job began on PR #12 before that merge. It does not change the v0.5.0 recommendation, v0.6.0 assets, IMDb document test or Yelp sentence outcomes. All student checkpoints are SST development-only; the original SST test was not reopened.','',
          '## Random initialization and additional unlabeled pretext data','',
          f'Fresh identical Transformer initialization for both arms; the replaced-token arm used {fit["rows"]-1024:,} unlabeled movie snippets for two epochs, plus 1,024 pretext-internal sentences. The detector is removed for SST. Both arms used the same downstream train rows, cached teacher objective, update counts and internal checkpoint-selection rule. The pretext arm receives extra data and compute; this is not a compute-matched claim.','',
          '| Arm | Checkpoint | Train-internal accuracy | Original SST dev | Dev CE | Downstream checkpoint wall s |', '|---|---|---:|---:|---:|---:|']
    for r in pre['runs']:
        b=r['best'];v=r['dev'];rows.append(f'| {r["arm"]} | {b["phase"]} E{b["epoch"]} | {pct(b["internal"]["accuracy"])} | {pct(v["accuracy"])} ({v["correct"]}/{v["n"]}) | {v["loss"]:.4f} | {r["charged_checkpoint_seconds"]:.1f} |')
    p0,p1=pre['runs'];d=p1['dev']['correct']-p0['dev']['correct']; rows+=['',f'Development difference: **{d:+d} sentences**, {100*(p1["dev"]["accuracy"]-p0["dev"]["accuracy"]):+.2f} pp. Pretext training checkpoint wall time {pre["pretext"]["wall_seconds"]:.1f} s. Pretext-internal token replacement balanced accuracy went from {pct(pre["pretext"]["history"][0]["balanced_accuracy"])} to {pct(pre["pretext"]["history"][-1]["balanced_accuracy"])}; that is not sentiment accuracy.','',
          '## Reuse existing teacher cache: confidence selection','',
          f'Stratum-matched same-size random vs highest-margin selections: {c["audit"]["each_arm"]:,} snippets per arm, {c["audit"]["intersection"]:,} shared. Original SST dev **{pct(c["runs"][0]["dev"]["accuracy"])}** vs **{pct(c["runs"][1]["dev"]["accuracy"])}**. Same prior random-origin feature student. Teacher margins were not assumed to be calibrated.','',
          '## Exploratory development-only error slices','',
          '| Slice | n | Incumbent | High margin | No pretext | Unlabeled pretext |', '|---|---:|---:|---:|---:|---:|']
    for name,r in diag['slices'].items():
        v=r['results']; rows.append(f'| {name} | {r["n"]} | {pct(v["historical_incumbent"]["accuracy"])} | {pct(v["stratified-high-margin"]["accuracy"])} | {pct(v["no-pretext"]["accuracy"])} | {pct(v["unlabeled-pretext"]["accuracy"])} |')
    rows+=['','Paired descriptive intervals on repeatedly used SST dev (not a fresh significance test):','']
    for n,q in diag['paired_development_only'].items():
        a0,b0=q['bootstrap_95']; rows.append(f'- `{n}`: {100*q["delta"]:+.2f} pp, exact-group 95% interval [{100*a0:+.2f}, {100*b0:+.2f}] pp.')
    rows+=['',f'{diag["all_models_wrong_on"]} examples were wrong for all five compared snapshots; this is not a noise-floor or irreducible-error estimate. The regular-expression subsets overlap, are not causally isolated, and the development set has been used repeatedly. Historically, the incumbent has 81.65% original SST dev and 82.76% known secondary original test. No new test result is claimed.','']
    recovery=a.pretext/'recovery.json'
    if recovery.exists():
        q=get_json(recovery); rows+=['','Recovery record: '+q['reason'],'']
    if a.tree_pair is not None:
        tr=get_json(a.tree_pair/'report.json'); rows+=['','## Train-tree structural ranking, original SST development only','',
           f'{tr["audit"]["pairs"]:,} genuine gold polarity reversals from verified train trees; same class-matched child texts and root replay, with only the relationship shuffled in control.','',
           '| Arm | Original SST dev | Frozen negation slice |','|---|---:|---:|']
        for r in tr['runs']:rows.append(f'| {r["arm"]} | {pct(r["dev"]["accuracy"])} ({r["dev"]["correct"]}/{r["dev"]["n"]}) | {pct(r["negation_slice"]["accuracy"])} ({r["negation_slice"]["correct"]}/{r["negation_slice"]["n"]}) |')
        rows+=['','The original train-tree mirror position check was rejected; exact normalized content-and-label multisets then matched all 8,544 official training roots. Only that verified alignment was used. No tree is used at inference, and no test was opened.','']
    rp=a.release/'RESULTS.md';rp.write_text('\n'.join(rows)); paths={'reports/pretext/RESULTS.md':rp,'docs/research/SST_PRETEXT_NEXT.md':Path('docs/research/SST_PRETEXT_NEXT.md'),
        'src/cpu_sentiment/research_pretext.py':Path('src/cpu_sentiment/research_pretext.py'),'src/cpu_sentiment/research_sst_slices.py':Path('src/cpu_sentiment/research_sst_slices.py'),
        'src/cpu_sentiment/research_confidence.py':Path('src/cpu_sentiment/research_confidence.py'),'scripts/package_pretext_followon.py':Path('scripts/package_pretext_followon.py'),
        'tests/test_research_pretext.py':Path('tests/test_research_pretext.py'),'configs/research-sst-pretext-v1.json':Path('configs/research-sst-pretext-v1.json'),
        'configs/research-sst-confidence-v1.json':Path('configs/research-sst-confidence-v1.json'),'reports/pretext/RESULTS.json':a.pretext/'report.json',
        'reports/pretext/sst-dev-slices.json':a.pretext/'sst-dev-slices.json','reports/pretext/confidence-comparator.json':a.confidence/'report.json',
        'reports/pretext/console.log':a.pretext.parent/'sst-pretext-console.log','reports/pretext/offline-tests.log':a.pretext/'offline-tests.log'}
    if recovery.exists():paths['reports/pretext/recovery.json']=recovery
    if a.tree_pair is not None:
        paths.update({'reports/tree-pair/RESULTS.json':a.tree_pair/'report.json','reports/tree-pair/audit.json':a.tree_pair/'audit.json',
                      'reports/tree-pair/console.log':a.tree_pair.parent/'sst-tree-pair-console.log',
                      'reports/tree-pair/initial-order-failure.log':a.tree_pair.parent/'sst-tree-initial-order-failure.log',
                      'docs/research/SST_TREE_PAIR.md':Path('docs/research/SST_TREE_PAIR.md'),
                      'src/cpu_sentiment/research_tree_audit.py':Path('src/cpu_sentiment/research_tree_audit.py'),
                      'src/cpu_sentiment/research_tree_pair.py':Path('src/cpu_sentiment/research_tree_pair.py'),
                      'configs/research-sst-tree-v1.json':Path('configs/research-sst-tree-v1.json'),
                      'configs/research-sst-tree-pair-v1.json':Path('configs/research-sst-tree-pair-v1.json')})
    if not all(p.is_file() for p in paths.values()):raise ValueError('Supplement is incomplete')
    archives=[];z=a.release/'sst-transformer-pretext-dev-source.zip';zip_paths(z,[(f'sst-transformer-pretext-dev/{n}',p) for n,p in paths.items()]);archives.append(z)
    best=min(pre['runs'],key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['arm']));b=a.pretext/best['arm']/best['best']['folder']
    if hashes(b)!=best['bundle_sha256']:raise ValueError('Pretext selected bundle changed')
    d={p.name:p for p in b.iterdir()};d.update({'RESULTS.md':rp,'TOKENIZER_APACHE-2.0.txt':Path('docs/kd/APACHE-2.0.txt'),'model-run.json':a.pretext/'report.json'})
    z=a.release/'sst-transformer-pretext-dev-model.zip';zip_paths(z,[(f'sst-transformer-pretext-dev-model/{n}',p) for n,p in d.items()]);archives.append(z)
    if a.tree_pair is not None:
        best_tree=min(tr['runs'],key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['arm']));b=a.tree_pair/best_tree['arm']/'bundle'
        if hashes(b)!=best_tree['bundle_sha256']:raise ValueError('Tree selected bundle changed')
        d={p.name:p for p in b.iterdir()};d.update({'RESULTS.md':rp,'TOKENIZER_APACHE-2.0.txt':Path('docs/kd/APACHE-2.0.txt'),'model-run.json':a.tree_pair/'report.json'})
        z=a.release/'sst-transformer-tree-dev-model.zip';zip_paths(z,[(f'sst-transformer-tree-dev-model/{n}',p) for n,p in d.items()]);archives.append(z)
    (a.release/'SHA256SUMS.txt').write_text(''.join(f'{sha256(z)}  {z.name}\n' for z in sorted(archives)))


if __name__=='__main__':main()

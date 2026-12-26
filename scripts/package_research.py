"""Package research runs without review text, test margins or optimizer state."""
import argparse
from pathlib import Path
import shutil

from package_kd import source_files,zip_paths
from cpu_sentiment.data import sha256
from cpu_sentiment.util import get_json,put_json

VERSION='v0.6.0'


def pc(x):return f'{100*x:.2f}%'


def pp(x):return f'{100*x:+.2f}'


def report(a,out):
    lr=get_json(a.run/'lexical'/'lexical-report.json'); px=get_json(a.run/'pseudo'/'report.json'); nn=get_json(a.run/'neural'/'neural-report.json'); sst=get_json(a.run/'sst-ordinal'/'report.json')
    surf=get_json(a.run/'sst-surface'/'report.json'); oof=get_json(a.run/'oof'/'report.json');
    f=get_json(a.eval/'freeze.json'); e=get_json(a.eval/'official-test-report.json'); assert sha256(a.eval/'freeze.json')==e['freeze_sha256']
    pre=a.run/'lexical-failed-serialization.log'; st=a.run/'sst-ordinal-failed-adapter.log'
    old=out/'RESULTS.md'; diff=e['paired_neural_minus_classical']; n=e['models']['neural']['all_rows']; c=e['models']['classical']['all_rows']
    ye=get_json(a.yelp/'report.json'); yp=get_json(a.yelp/'freeze.json'); assert sha256(a.yelp/'freeze.json')==ye['freeze_sha256']
    pilot=get_json(a.run/'sst-teacher-pilot'/'report.json') if (a.run/'sst-teacher-pilot'/'report.json').exists() else None
    r=['# Research cycle 1: full IMDb reviews and SST ordinal transfer','',
       f'**Official IMDb full-review test:** frozen classical model **{pc(c["accuracy"])}** ({c["correct"]:,}/{c["n"]:,}); independently trained random-init neural model **{pc(n["accuracy"])}** ({n["correct"]:,}/{n["n"]:,}). These are not SST sentence-Transformer scores.', '',
       '## Original SST sentence Transformer: development only','',
       f'Historical starting checkpoint on original SST dev: **{pc(sst["baseline"]["accuracy"])}** ({sst["baseline"]["correct"]}/{sst["baseline"]["n"]}). The original SST test was not opened in this cycle. Historic v0.5.0 secondary 82.76% remains unchanged.', '',
       '| Fixed final arm | Original SST dev | Internal SST | Update wall seconds |','|---|---:|---:|---:|']
    for m in sst['runs']+surf['runs']:r.append(f'| {m["arm"]} | {pc(m["dev"]["accuracy"])} ({m["dev"]["correct"]}/{m["dev"]["n"]}) | {pc(m["history"][-1]["internal"]["accuracy"])} | {m["charged_checkpoint_seconds"]:.1f} |')
    best_sst=min(sst['runs']+surf['runs'],key=lambda m:(-m['dev']['accuracy'],m['dev']['loss'],m['arm']))
    best_sst=dict(best_sst,family='sst-surface' if any(m['arm']==best_sst['arm'] for m in surf['runs']) else 'sst-ordinal')
    r+=['',f'Dev-only experimental nomination: **{best_sst["arm"]}** at {pc(best_sst["dev"]["accuracy"])}. Delta versus the unchanged starting checkpoint: **{pp(best_sst["dev"]["accuracy"]-sst["baseline"]["accuracy"])} pp**. This repeatedly used development set cannot establish a new held-out improvement. The ordinal head is training-only.','',
        '## External transfer: UCI Yelp sentence polarity','',
        f'Pre-frozen prior Transformer **{pc(ye["baseline"]["accuracy"])}** ({ye["baseline"]["correct"]}/1,000); pre-frozen SST-dev experiment `{yp["selected"]["arm"]}` **{pc(ye["candidate"]["accuracy"])}** ({ye["candidate"]["correct"]}/1,000). This is a different domain with deliberately clear labels, not an original SST held-out score. Known exact original SST train matches: {ye["exact_original_sst_train_overlap_rows"]}.', '',
        f'Paired difference **{pp(ye["paired_candidate_minus_baseline"]["delta"])} pp**, grouped bootstrap 95% **[{pp(ye["paired_candidate_minus_baseline"]["bootstrap_95"][0])}, {pp(ye["paired_candidate_minus_baseline"]["bootstrap_95"][1])}] pp**. Retain the existing Transformer recommendation.', '',
        '## IMDb development: all candidates','',
        f'Duplicate-grouped training partition: {lr["audit"]["train"]:,} fit and {lr["audit"]["dev"]:,} dev rows, {lr["audit"]["duplicate_groups"]} exact normalized duplicate groups, and {lr["audit"]["conflicting_groups"]} conflicting groups. Vocabulary and supervised transforms were fit only on the fit side.', '',
        '| Run | Dev accuracy | BCE |','|---|---:|---:|']
    for q in lr['runs']+lr['blends']+px.get('runs',[]):r.append(f'| {q["name"]} | {pc(q["dev"]["accuracy"])} | {q["dev"]["loss"]:.4f} |')
    for q in nn['runs']:
        b=q['best'];s=q['spec'];r.append(f'| {s["mode"]} seed {s["seed"]}, E{b["epoch"]} | {pc(b["dev"]["accuracy"])} | {b["dev"]["loss"]:.4f} |')
    for q in oof['runs']:
        b=q['best']; r.append(f'| {q["name"]}, E{b["epoch"]} | {pc(b["dev"]["accuracy"])} | {b["dev"]["loss"]:.4f} |')
    r+=['',f'The SST surface-pair iteration changed token IDs in {surf["audit"]["tokens_changed"]:,}/{surf["audit"]["polar_rows"]:,} fit sentences while preserving labels. The IMDb cross-fitted teacher is a new train-only lexical model fitted separately inside three exact-review-group folds, not an imported pretrained model.']
    if 'accepted' in px:r+=['',f'Matched semisupervised stage accepted {px["accepted"]:,} balanced unlabeled IMDb reviews at weight {px["augmentation_weight"]:.2f}; the replay control duplicated the same number of fit examples with identical weights. These are heuristic train-derived pseudo-labels.']
    r+=['','## IMDb one-shot official review test','',f'Freeze SHA256: `{e["freeze_sha256"]}`. The freeze selects a standalone classical and a random-init standalone neural model by dev before download; an optional lexical blend is evaluated only if selected under the predeclared rule.','',
       '| Frozen arm | Dev | All IMDb test rows | Wilson 95% | Exact-no-known-overlap slice |', '|---|---:|---:|---:|---:|']
    for name,m in e['models'].items():
        v=m['all_rows']; lo,hi=v['wilson_95']; a1=m['slices']['no_exact_known_overlap']; r.append(f'| {name}: `{f["models"][name]["candidate"]["name"]}` | {pc(f["models"][name]["candidate"]["dev"]["accuracy"])} | {pc(v["accuracy"])} ({v["correct"]:,}/{v["n"]:,}) | {pc(lo)}–{pc(hi)} | {pc(a1["accuracy"])} ({a1["n"]:,}) |')
    lo,hi=diff['bootstrap_95']; z=e['audit']
    r+=['',f'Neural minus classical paired effect: **{pp(diff["delta"])} pp**, exact-review-group bootstrap 95% **[{pp(lo)}, {pp(hi)}] pp**; neural-only correct {diff["only_a_correct"]:,}, classical-only correct {diff["only_b_correct"]:,}. The interval conditions on selected models and does not imply independent examples across near-duplicates, domains or collection sources.', '',
        f'Exact normalized test overlap: {z["fit_overlap_rows"]} rows with fit, {z["dev_overlap_rows"]} with model-selection dev, {z["pseudo_overlap_rows"]} with the selected pseudo pool; {z["test_exact_groups"]:,} distinct test groups. All rows remain in the primary evaluation. Exact normalization does not detect paraphrases or hidden overlap.', '',
        '| Review size | Classical | Neural |','|---|---:|---:|']
    for k in ('at_most_128_words','129_to_320_words','over_320_words'):
        ca=e['models']['classical']['slices'][k]; nd=e['models']['neural']['slices'][k]; r.append(f'| {k.replace("_"," ")} (n={ca["n"]:,}) | {pc(ca["accuracy"])} | {pc(nd["accuracy"])} |')
    r+=['','## Resource use and corrections','',
        f'Lexical successful invocation: {lr["this_invocation_seconds"]:.1f} s; pseudo stage: {px.get("elapsed_seconds",0):.1f} s; report-scored IMDb holdout: {e["wall_seconds"]:.1f} s. Neural checkpointed arm times: '+', '.join(f'{q["spec"]["mode"]} {q["charged_checkpoint_wall_seconds"]:.1f} s' for q in nn['runs'])+'. Times are process wall time, not account billing; overlapping one-CPU-quota jobs and initial failed invocations are not a summed bill.', '']
    if pilot is not None:
        a1=pilot['dev']; b1=pilot['best_dev_blend'];r += [f'- Alternate five-class teacher pilot on reused SST dev: primary {pc(a1["primary"]["accuracy"])}, synthetic-trained alternate {pc(a1["alternate"]["accuracy"])}, best fixed mixture {pc(b1["accuracy"])}; alternate-only correct {a1["alternate_only_correct"]}. Gate passed: **{pilot["eligible_for_further_training"]}**. These are teacher diagnostics, not student results.']
    if (a.run/'resource-interruptions.log').exists():r+=['- Concurrent training and testing briefly exceeded the 4 GiB sandbox limit. Both SST arms resumed from their last committed batch checkpoints under sequential execution. Uncommitted updates were not retained, and time in the uncommitted tails is not included in checkpointed-arm timing.']
    if pre.exists():r+=['- Lexical initialization initially fitted an arm but could not serialize NumPy vocabulary indices as JSON. Converted vocabulary indices to Python ints; the failed run made no valid checkpoint and no test access.']
    if st.exists():r+=['- First SST launch passed strings to a row-based tokenizer adapter and failed before optimization. Corrected the input adapter; no completed training was rerun.']
    r+=['','[Protocols](../../docs/research/PROTOCOL.md) · [Model card](../../docs/research/MODEL_CARD.md).','']
    old.write_text('\n'.join(r),encoding='utf-8')
    return best_sst


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('run','eval','yelp','release'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path('.')); a=p.parse_args()
    out=a.repo/'reports'/'research'; out.mkdir(parents=True,exist_ok=True); a.release.mkdir(parents=True,exist_ok=True)
    files={
      'lexical-dev.json':a.run/'lexical'/'lexical-report.json','pseudo-dev.json':a.run/'pseudo'/'report.json','neural-dev.json':a.run/'neural'/'neural-report.json',
      'sst-ordinal-dev.json':a.run/'sst-ordinal'/'report.json','sst-surface-dev.json':a.run/'sst-surface'/'report.json','imdb-oof-dev.json':a.run/'oof'/'report.json','imdb-freeze.json':a.eval/'freeze.json','imdb-opened.json':a.eval/'official-test-opened.json',
      'imdb-official-test.json':a.eval/'official-test-report.json','offline-tests.log':a.run/'offline-tests.log',
      'yelp-freeze.json':a.yelp/'freeze.json','yelp-opened.json':a.yelp/'opened.json','yelp-external.json':a.yelp/'report.json','yelp-console.log':a.run/'yelp-console.log',
      'teacher-pilot.json':a.run/'sst-teacher-pilot'/'report.json','teacher-pilot-console.log':a.run/'sst-teacher-pilot-console.log',
      'resource-interruptions.log':a.run/'resource-interruptions.log','environment.txt':a.run/'environment.txt',
      'lexical-failure.log':a.run/'lexical-failed-serialization.log','sst-adapter-failure.log':a.run/'sst-ordinal-failed-adapter.log',
      'lexical-console.log':a.run/'lexical-console.log','pseudo-console.log':a.run/'pseudo-console.log','neural-console.log':a.run/'neural-console.log',
      'sst-console.log':a.run/'sst-ordinal-console.log','sst-surface-console.log':a.run/'sst-surface-console.log','oof-console.log':a.run/'oof-console.log','official-test-console.log':a.run/'official-test-console.log'}
    for n,f in files.items():
        if f.is_file():shutil.copyfile(f,out/n)
    winner=report(a,out); f=get_json(a.eval/'freeze.json'); archives=[]
    card=a.repo/'docs/research/MODEL_CARD.md'; proto=a.repo/'docs/research/PROTOCOL.md'
    shared={'MODEL_CARD.md':card,'PROTOCOL.md':proto,'RESULTS.md':out/'RESULTS.md','CODE_LICENSE.txt':a.repo/'LICENSE'}
    for track in ['classical','neural']+(['blend'] if 'blend' in f['models'] else [])+['sst-dev-only']:
        home=f'sentiment-research-{track}-{VERSION}'; d=dict(shared)
        if track in ('classical','neural'):
            b=a.eval/'bundles'/track; assert {p.name:sha256(p) for p in b.iterdir()}==f['models'][track]['sha256']; d.update({p.name:p for p in b.iterdir()}); d['freeze.json']=a.eval/'freeze.json'
        elif track=='blend':
            for v in ('word','char'):
                b=a.eval/'bundles'/('blend-'+v); assert {p.name:sha256(p) for p in b.iterdir()}==f['models']['blend-'+v]['sha256']; d.update({f'{v}/{p.name}':p for p in b.iterdir()})
            tmp=out/'blend-config.json'; put_json(tmp,f['models']['blend']['candidate']); d['blend.json']=tmp;d['freeze.json']=a.eval/'freeze.json'
        else:
            b=a.run/winner['family']/winner['arm']/'bundle'; assert {p.name:sha256(p) for p in b.iterdir()}==winner['bundle_sha256']; d.update({p.name:p for p in b.iterdir()}); d['SST-DEV-ONLY.json']=out/(winner['family']+'-dev.json');d['TOKENIZER_APACHE-2.0.txt']=a.repo/'docs/kd/APACHE-2.0.txt'
        z=a.release/(home+'.zip');zip_paths(z,[(f'{home}/{n}',p) for n,p in d.items()]); archives.append(z)
    pre=f'sentiment-research-{VERSION}-source'; z=a.release/(pre+'.zip'); zip_paths(z,[(f'{pre}/{p.relative_to(a.repo).as_posix()}',p) for p in source_files(a.repo)]); archives.append(z)
    (a.release/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in sorted(archives)))


if __name__=='__main__':main()

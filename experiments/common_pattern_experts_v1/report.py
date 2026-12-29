"""Independently recount every candidate; archive all weights, including failures."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path): return json.loads(path.read_text())
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    a = p.parse_args(); w = a.run
    complete = read(w/'complete.json'); freeze = read(w/'freeze.json')
    results = read(w/'results.json'); rows = results['candidates']
    assert len(rows) == 5
    for name, value in freeze['sources'].items(): assert digest(HERE/name) == value
    if complete['status'] == 'validation_gate_failed':
        assert not (w/'test-start.json').exists() and not (w/'nomination.json').exists()
        assert not any(r['passes_gate'] for r in rows)
    out = HERE/'results'; out.mkdir(exist_ok=True)
    recount = {}
    audit = read(w/'pattern-audit.json'); baseline = read(w/'parent-pattern-diagnostic.json')
    lines = ['# Common sentiment patterns, specialists and compression', '',
        'This bounded local Jetson study tests five fixed continuations from the same '
        'standalone phrase Transformer. The classical teacher is used only during '
        'training. No inference API, paid model or external compute was used.', '',
        '## Design', '',
        'Control replays existing real data. Patterns adds rule-labelled examples '
        'of direct evaluation, contrast, negation, changed expectations and irrelevant '
        'context in short/long forms. Experts uses two dense classifier heads sharing '
        'one attention backbone and learns input-based routing. Combined uses both. '
        'Compressed trains one head to imitate the better validation-ranked expert '
        'mixture. Each arm trains for 1,000 updates; its sole candidate averages '
        'updates 500, 750 and 1,000. This is a lightweight proof of concept, not '
        'a sparse large-scale MoE or a merge of independent pretrained backbones.', '',
        '## Data-quality boundaries', '',
        f"Generated 10,000 training and 2,000 held-template diagnostic examples; retained **{audit['retained']['train']} / {audit['retained']['heldout']}**. "
        f"Removed {audit['ambiguous_token_classes']} contradictory token-equivalence classes "
        f"({audit['ambiguous_rows']['train']} train and {audit['ambiguous_rows']['heldout']} diagnostic rows), plus duplicates. "
        'Both sides were excluded rather than assigning arbitrary labels to identical '
        'model inputs. Train and diagnostic exclusions are reported separately; '
        'synthetic scores are not independent evidence of real-world '
        'generalization. The fixed tokenizer loses order beyond trigrams and drops '
        'unknown phrases. Experts cannot recover information discarded at tokenization.', '',
        '`test_data_used: false` in the generator audit refers to the official '
        'IMDb/SST tests. Synthetic labels were available during the token-ambiguity '
        'audit; these are authored diagnostics, not a secret or independent test set.', '',
        'Templates and lexicons are authored, combinatorial and weakly labelled. '
        'They are not thousands of independent human judgments. Explicit final '
        'evaluations can create lexical shortcuts. Held-out templates share semantic '
        'families and vocabulary with training. Synthetic accuracy never selects '
        'the candidate for official testing.', '',
        'The first preflight stopped on contradictory synthetic labels. A second '
        'attempt was interrupted to fix dangling punctuation after optional verdict '
        'removal. Neither selected a candidate or opened official tests. Their local '
        'records are preserved separately; the completed run uses the corrected '
        'generator and rejects all members of contradictory classes.', '',
        '## Development results', '',
        'Gate: at least **2,873/3,078 IMDb** and **702/872 SST** correct. '
        'Classical teacher: 2,863 / 693. Starting Transformer: 2,871 / 701.', '',
        '| Arm | IMDb correct | SST correct | Pattern diagnostic | Both gates |',
        '|---|---:|---:|---:|---|',
        f"| Starting Transformer | 2,871 | 701 | {baseline['accuracy']:.2%} | — |"]
    for row in rows:
        assert digest(Path(row['file'])) == row['weights_sha256']
        for domain in ('imdb','sst','patterns'):
            with np.load(w/f"{row['name']}-{domain}.npz") as z:
                count = sum(int((float(x)>0)==int(y)) for x,y in zip(z['logits'],z['labels']))
                n = len(z['labels'])
            metric = row['pattern_diagnostic'] if domain == 'patterns' else row['validation'][domain]
            assert count == metric['correct'] and n == metric['n']
            recount[row['name']+'/'+domain] = dict(correct=count,n=n)
        v = row['validation']; d = row['pattern_diagnostic']
        lines.append(f"| {row['name']} | {v['imdb']['correct']} | {v['sst']['correct']} | {d['accuracy']:.2%} ({d['correct']}/{d['n']}) | {row['passes_gate']} |")
    lines += ['', 'Synthetic family and neutral-context-length slices are preserved in '
        '`results/results.json`. Candidate recipes and averaging were fixed before '
        'training. The compression teacher was chosen by the prespecified development '
        'rule; there was no within-arm endpoint selection.', '']
    lines += ['## Pattern-family and length diagnostics', '',
        '| Slice | Parent | Control | Patterns | Experts | Combined | Compressed |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for kind in ('family','neutral_sentences'):
        for key, metric in baseline['slices'][kind].items():
            values = [metric] + [row['pattern_diagnostic']['slices'][kind][key] for row in rows]
            label = key if kind == 'family' else key+' neutral sentences'
            lines.append('| '+label+' | '+' | '.join(f"{m['correct']/m['n']:.2%}" for m in values)+' |')
    lines += ['', 'Longer synthetic inputs are produced by neutral context padding; '
        'they are not substitutes for naturally written long reviews.', '']
    routing = read(w/'routing-audit.json')
    lines += ['## Did the heads specialize?', '',
        'The following post-training development diagnostic did not select or change '
        'any model. Expert 0 received additional SST supervision; expert 1 IMDb '
        'supervision. Inference always uses the learned mixture, never a known dataset ID.', '',
        '| Arm / domain | Expert 0 correct | Expert 1 correct | Mixture correct | Mean gate 0 / 1 |',
        '|---|---:|---:|---:|---|']
    for name, domains in routing['results'].items():
        for domain, m in domains.items():
            lines.append(f"| {name} / {domain} | {m['expert_correct'][0]} | {m['expert_correct'][1]} | {m['mixture_correct']} | {m['mean_gate'][0]:.3f} / {m['mean_gate'][1]:.3f} |")
    lines += ['', 'Routing favored the intended heads, but their predictions agreed '
        'on 99.3–99.9% of examples across these slices. They developed little '
        'complementary behavior. This small shared-backbone trial does not rule out '
        'independently trained experts. The 12 contradictory training rows demonstrate '
        'some lost distinctions, but do not establish that tokenization explains '
        'most remaining errors.', '', '## Official-test status', '']
    if (w/'test-results.json').exists():
        test = read(w/'test-results.json'); nominee = read(w/'nomination.json')['selected']
        lines += [f"Only validation-nominated **{nominee['name']}** was official-test scored.", '',
            '| Dataset | Classical teacher | Starting Transformer | Candidate |', '|---|---:|---:|---:|']
        for domain, parent, teacher in [('imdb',22990,22993),('sst',1455,1439)]:
            m = test[domain]
            with np.load(w/f'test-{domain}.npz') as z:
                count = sum(int((float(x)>0)==int(y)) for x,y in zip(z['logits'],z['labels']))
                assert count == m['correct']
            lines.append(f"| {domain} | {teacher/m['n']:.4%} ({teacher}/{m['n']}) | {parent/m['n']:.4%} ({parent}/{m['n']}) | {m['accuracy']:.4%} ({m['correct']}/{m['n']}) |")
        lines += ['', f"Strict teacher-on-both objective achieved: **{test['beats_teacher_on_both']}**. Equal-dataset mean: **{test['equal_dataset_mean']:.4%}**. An average gain cannot compensate for a per-dataset regression."]
    else:
        lines += ['**No candidate passed both development gates. No official-test evaluation occurred.** '
            'The prior official scores remain 91.960% IMDb and 79.901% SST. '
            'These follow-ups have not established an improvement on both real datasets.']
    lines += ['', '## Artifacts and limitations', '',
        'All 15 endpoint checkpoints and five averaged candidates are retained. '
        'Arms match initialization, real-data replay and update counts, not total '
        'compute or parameter count. The specialist auxiliary losses are part of '
        'the intervention, so this does not isolate architecture from every loss '
        'change. The study uses one seed, reused development data and inherited teacher '
        'vocabulary/supervision. Synthetic gains alone are insufficient to promote '
        'a model. Existing released checkpoints remain available.', '',
        '[Frozen plan](PLAN.md) · [Full metrics](results/results.json) · '
        '[Data audit](results/pattern-audit.json) · [Independent recount](results/recount.json)', '',
        '[Download weights and evidence](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-common-pattern-experts-v1)', '',
        '```bash', 'python experiments/common_pattern_experts_v1/test_model.py',
        'python experiments/common_pattern_experts_v1/run.py --parent /path/to/phrase-run --out /path/to/new-run',
        'python experiments/common_pattern_experts_v1/audit_routing.py --parent /path/to/phrase-run --run /path/to/new-run',
        '# Only if nomination.json exists:',
        'python experiments/common_pattern_experts_v1/finalize.py --parent /path/to/phrase-run --run /path/to/new-run --archive /path/to/archive',
        'python experiments/common_pattern_experts_v1/report.py --parent /path/to/phrase-run --run /path/to/new-run', '```', '']
    for path in w.glob('*.json'): shutil.copy2(path, out/path.name)
    (out/'recount.json').write_text(json.dumps(recount,indent=2)+'\n')
    (HERE/'README.md').write_text('\n'.join(lines))
    support = w/'inference-support'; support.mkdir(exist_ok=True)
    for name in ('expert_model.py','base_model.py','predict.py'): shutil.copy2(HERE/name,support/name)
    source = HERE.parent/'phrase_set_transformer_v1'
    assert digest(source/'tokenizer.py') == freeze['helper_sources']['tokenizer.py']
    shutil.copy2(source/'tokenizer.py',support/'tokenizer.py')
    shutil.copy2(a.parent/'data/vocab.json',support/'vocab.json')
    configs = support/'configs'; configs.mkdir(exist_ok=True)
    tested_name = read(w/'nomination.json')['selected']['name'] if (w/'test-results.json').exists() else None
    for row in rows:
        (configs/(row['name']+'.json')).write_text(json.dumps(dict(arch=freeze['arch'],experts=row['experts'],weights_sha256=row['weights_sha256'],teacher_needed=False,dataset_id_needed=False,official_test_scored=row['name']==tested_name),indent=2)+'\n')
    (support/'README.md').write_text('Copy the desired `<arm>-averaged.safetensors` here as `model.safetensors` and its `configs/<arm>.json` as `model.json`. Then run `python predict.py --text "Your review"`. Requires PyTorch and safetensors. These archived candidates are research artifacts, not all qualified models. No classical teacher is needed.\n')
    prior = w/'preflight-records'; prior.mkdir(exist_ok=True)
    for name in ('common-pattern-experts-v1','common-pattern-experts-v1-run2'):
        old = w.parent/name
        if not old.exists(): continue
        target = prior/name; target.mkdir(exist_ok=True)
        for filename in ('freeze.json','interrupted.json'):
            if (old/filename).exists(): shutil.copy2(old/filename,target/filename)
        if (old/'source-before-formatting-fix').exists():
            shutil.copytree(old/'source-before-formatting-fix',target/'source-before-formatting-fix',dirs_exist_ok=True)
        logname = 'common-pattern-experts.log' if name == 'common-pattern-experts-v1' else 'common-pattern-experts-run2.log'
        if (w.parent/logname).exists(): shutil.copy2(w.parent/logname,target/'run.log')
    archive = w/'common-pattern-experts-v1.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(w.rglob('*')):
            if path.suffix in ('.json','.jsonl','.npz','.safetensors','.py','.md','.log'):
                z.write(path,path.relative_to(w))
        z.write(out/'recount.json','recount.json')
    print(json.dumps(dict(archive=str(archive),sha256=digest(archive),status=complete['status'])))


if __name__ == '__main__': main()

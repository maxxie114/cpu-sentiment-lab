"""Independently recount predictions and publish a completed experiment report."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);a=p.parse_args();w=a.work
    complete=read(w/'complete.json');r=read(w/'test-results.json');n=read(w/'nomination.json');freeze=read(w/'freeze.json')
    assert n['freeze_sha256']==sha(w/'freeze.json') and r['nomination_sha256']==sha(w/'nomination.json')
    assert complete['weights_archive_sha256']==sha(w/'joint-sft-dpo-v1-models.zip')
    assert sha(Path(n['selected']['file']))==n['selected']['weights_sha256']
    for rel,h in freeze['sources'].items():assert sha(ROOT/rel)==h
    verification={}
    for domain in ('imdb','sst'):
        z=np.load(w/f'test-{domain}.npz');y=z['labels'];pred=z['logits']>0
        correct=sum(int(a==b) for a,b in zip(pred,y))
        assert correct==r[domain]['correct'] and len(y)==r[domain]['n']
        if domain=='sst':
            prior=np.load(w.parent/'full-review-sst-transfer-v1/sst_official_test_reused-distilled.npz')
            assert np.array_equal(y,prior['labels']);previous=prior['logits']>0
        else:previous=np.load(w.parent/'full-review-distillation-v2/test-predictions/distilled.npy')>0
        assert float(np.mean(previous==y))==r['baseline'][domain]
        verification[domain]={'n':len(y),'correct':correct,'corrected_parent_errors':int(((pred==y)&(previous!=y)).sum()),'new_errors_vs_parent':int(((pred!=y)&(previous==y)).sum()),'logits_sha256':sha(w/f'test-{domain}.npz')}
    assert abs(r['mean_accuracy']-sum(r[d]['accuracy'] for d in ('sst','imdb'))/2)<1e-12
    with zipfile.ZipFile(w/'joint-sft-dpo-v1-models.zip') as z:
        assert hashlib.sha256(z.read('selected-model/model.safetensors')).hexdigest()==n['selected']['weights_sha256']
    out=HERE/'results';out.mkdir(exist_ok=True)
    for name in ('freeze.json','data-audit.json','baseline-validation.json','reference-freeze.json','nomination.json','test-results.json','verification.json','complete.json'):
        shutil.copy2(w/name,out/name)
    (out/'independent-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    history=[]
    for arm in ('joint_sft','joint_sft_dpo'):
        h=read(w/arm/'history.json');assert len(h)==8 and h[-1]['step']==4000
        for item in h:
            assert sha(Path(item['file']))==item['weights_sha256']
            for domain in ('sst','imdb'):
                z=np.load(w/'validation-predictions'/f"{arm}-{item['epoch']}-{domain}.npz")
                assert int(((z['logits']>0)==z['labels']).sum())==item['validation'][domain]['correct']
        shutil.copy2(w/arm/'history.json',out/f'{arm}-history.json');history.extend(h)
    release='https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-joint-sft-dpo-v1'
    chosen=n['selected'];met='met' if r['target_met'] else 'not met'
    lines=['# Joint SST/IMDb adaptation: SFT versus SFT + DPO','',
      f"Completed December 29, 2026 UTC. **85% equal-dataset mean target {met}: {100*r['mean_accuracy']:.4f}%.**",
      f"Validation selected **{chosen['arm']}, block {chosen['epoch']}**. This endpoint alone was scored on both reused official test sets; tests did not select the winner.",'',
      '| Official test | Starting IMDb-distilled model | Selected joint model | Change |',
      '|---|---:|---:|---:|']
    for domain in ('imdb','sst'):
        q=r[domain];b=r['baseline'][domain]
        lines.append(f"| {domain.upper()} | {100*b:.4f}% | **{100*q['accuracy']:.4f}% ({q['correct']}/{q['n']})** | {100*(q['accuracy']-b):+.4f} pp |")
    lines += [f"| Equal-dataset mean | {100*r['baseline']['mean_accuracy']:.4f}% | **{100*r['mean_accuracy']:.4f}%** | {100*(r['mean_accuracy']-r['baseline']['mean_accuracy']):+.4f} pp |",'',
      '## What changed','',
      'Both arms start from the same 2,296,129-parameter IMDb-trained Transformer. They see the same 6,909 SST roots, 60,168 training phrases, 21,694 IMDb gold reviews and 8,192 existing soft-pseudo reviews, with equal loss weight per domain. Each arm has 4,000 updates. No new pretrained weights, generated reviews, Jev, Hyperagent, or other paid inference calls. All input tokens are retained; one shared head serves both datasets without dataset routing.','',
      'The plain arm uses supervised/soft-target cross-entropy. The DPO arm adds a 0.25-weighted binary preference objective relative to the frozen parent, beta=0.5, on gold labels only. Preferences are correct-versus-incorrect classes derived from existing labels; this is not human preference data or generative reasoning. It tests whether the optimization objective helps beyond joint data exposure.','',
      '## Complete validation trajectory','',
      'Blocks are 500 optimizer updates, not complete dataset passes. The unchanged parent was also eligible for selection. Both datasets have equal weight in nomination.','',
      '| Arm | Block | SST dev | IMDb dev | Mean | Mean log loss |', '|---|---:|---:|---:|---:|---:|']
    base=read(w/'baseline-validation.json')
    lines.append(f"| parent | 0 | {100*base['sst']['accuracy']:.4f}% | {100*base['imdb']['accuracy']:.4f}% | {100*base['mean_accuracy']:.4f}% | {base['mean_loss']:.6f} |")
    for q in history:
        v=q['validation'];lines.append(f"| {q['arm']} | {q['epoch']} | {100*v['sst']['accuracy']:.4f}% | {100*v['imdb']['accuracy']:.4f}% | {100*v['mean_accuracy']:.4f}% | {v['mean_loss']:.6f} |")
    lines += ['', '## Interpretation and limits','',
      'Validation log loss is reported alongside accuracy: an objective can improve the number of correct labels while worsening probability quality. No calibration was fitted. Accuracy determined nomination according to the frozen rule; the loss only broke exact accuracy ties.', '',
      'This is one seed and one fixed hyperparameter setting for each arm, not a universal ranking of SFT, DPO, PPO or GRPO. Only the validation-selected endpoint received final test evaluation, so the arm comparison is on validation. Shared benchmark history makes these exploratory reused-test results. Exact-match exclusions do not rule out paraphrases, teacher exposure or all historical overlap. The 6,047-row SST training-root comparison corpus is no longer a valid evaluation endpoint for this continuation because it overlaps its supervised training data.','',
      'The shared architecture makes predictions on sentences and reviews, but two movie-sentiment datasets do not establish broad generalization to unrelated domains. The 85% goal is the arithmetic average of two accuracies, not pooled accuracy and not a claim that each dataset exceeds 85%. No further training was launched after final scoring.','',
      '## Verification and artifacts','',
      '[Frozen protocol](PROTOCOL.md) · [Configuration](config.json) · [Nomination](results/nomination.json) · [Test results](results/test-results.json) · [Independent recount](results/independent-verification.json)', '',
      f'[Download standalone selected model, vocabulary, inference code and all 16 epoch checkpoints]({release}). The selected weights are also included separately inside the archive. Logits and labels for the final tests are included without raw test text. Numeric training arrays and optimizer states remain locally archived.', '',
      'Verification covers the exact DPO/categorical identity, gradient signs, deterministic nonduplicating pool draws, all 32 saved epoch/domain validation counts, both final test counts, nomination/source/weight hashes, and the selected weight payload inside the ZIP.', '',
      '## Reproduction','',
      'Use the full-review Jetson environment (or compatible CPU environment) and the existing archive layout. The earlier experiment supplies the frozen parent, tokenized IMDb inputs, pinned SST training source, and official test files. A fresh output directory is required. Run on CPU with `--device cpu` if desired; training speed and numerical outcomes can differ.', '',
      '```bash',
      'python experiments/joint_sft_dpo_v1/test_objective.py',
      'python experiments/joint_sft_dpo_v1/run.py \\',
      '  --archive /path/to/archive \\',
      '  --out /path/to/new-output \\',
      '  --imdb-test /path/to/test-00000-of-00001.parquet --device cuda',
      'python experiments/joint_sft_dpo_v1/report.py --work /path/to/new-output',
      '```','']
    (HERE/'README.md').write_text('\n'.join(lines))
    headline=f"**Joint SST/IMDb adaptation:** [Matched SFT vs SFT + DPO](experiments/joint_sft_dpo_v1/README.md): selected {chosen['arm']} scores **{100*r['imdb']['accuracy']:.2f}% IMDb**, **{100*r['sst']['accuracy']:.2f}% SST**, equal-dataset mean **{100*r['mean_accuracy']:.2f}%**; 85% target {met}."
    p=ROOT/'README.md';s=p.read_text();s=s.replace('**Detailed research history:**',headline+'\n\n**Detailed research history:**');p.write_text(s)
    p=ROOT/'reports/RESULTS.md';p.write_text(p.read_text()+'\n## December 29, 2026 UTC: joint SST/IMDb adaptation\n\n'+headline.replace('(experiments/','(../experiments/')+'\n')
    p=ROOT/'docs/research/CHRONOLOGICAL_RESEARCH_REPORT.md';p.write_text(p.read_text()+f"\n## Follow-up: December 29, 2026 UTC — joint sentence/review SFT and DPO\n\n"+headline.replace('(experiments/','(../../experiments/')+'\n\nThe frozen pre-training protocol, complete 16-block trajectories, final selection and raw count verification are in the linked report. This continuation uses genuine SST training labels plus IMDb replay, and therefore supersedes the earlier zero-shot SST transfer interpretation for its new weights.\n')
    print(json.dumps(dict(selected=chosen['arm'],test=r,verification=verification),indent=2))

if __name__=='__main__':main()

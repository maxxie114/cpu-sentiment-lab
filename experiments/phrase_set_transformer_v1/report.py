"""Recount saved validation/test decisions and publish the gated run outcome."""
import argparse,json,hashlib,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);a=p.parse_args();w=a.work
 status=read(w/'complete.json');freeze=read(w/'training-freeze.json');audit=read(w/'data/audit.json');tv=audit['teacher_validation']
 history=[];verification={}
 for p in sorted(w.glob('*-history.json')):
  h=read(p);history.extend(h)
  for row in h:
   assert sha(Path(row['file']))==row['weights_sha256']
   for domain in ('imdb','sst'):
    path=w/'validation'/f"{row['arm']}-{row['step']}-{domain}.npz";z=np.load(path)
    correct=sum(int((float(s)>0)==int(y)) for s,y in zip(z['logits'],z['labels']))
    assert correct==row['validation'][domain]['correct']
    verification[f"{row['arm']}/{row['step']}/{domain}"]={'correct':correct,'n':len(z['labels']),'sha256':sha(path)}
 out=HERE/'results';out.mkdir(exist_ok=True)
 for p in w.glob('*.json'):shutil.copy2(p,out/p.name)
 shutil.copy2(w/'data/audit.json',out/'data-audit.json')
 for n,h in freeze['sources'].items():assert sha(HERE/n)==h
 lines=['# Standalone phrase Transformer: teacher-imitation screen and refinement','',
  'The objective is to beat the frozen classical teacher on **both** IMDb and SST, with no teacher or classical predictor at inference. Existing releases remain available; failed candidates do not replace them.','',
  f"Run status: **{status['status']}**.",'',
  '## Architecture and supervision','',
  'A standalone set-attention Transformer with a 180,000-entry train-derived word/phrase vocabulary, learned 32-dimensional phrase embeddings, width 64, eight attention-pooling queries and two Transformer encoder blocks. It uses fixed negation-aware unigrams/bigrams/trigrams as tokens. All known phrase IDs are retained without truncation; global word order beyond those n-grams is not represented. This is a different architecture from the earlier sequential WordPiece Transformer.','',
  'All neural weights start randomly. Auxiliary regression teaches phrase representations using teacher coefficient, NB scale, contribution and scale-squared targets; document MSE teaches the teacher’s margins. These are privileged training targets, not teacher-free training. They are absent from the exported predictor. Only the vocabulary, fixed tokenizer, learned neural weights and ordinary phrase-count features are needed at inference. There is no copied coefficient table, NB transform, classical-score bypass, ensemble or dataset router in the forward pass.','',
  'The learner is inspired by [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html); it is an adaptation rather than a reproduction of that paper.','',
  '## Validation trajectory','',
  f"Classical teacher: IMDb **{100*tv['imdb']['accuracy']:.4f}% ({tv['imdb']['correct']}/{tv['imdb']['n']})**, SST **{100*tv['sst']['accuracy']:.4f}% ({tv['sst']['correct']}/{tv['sst']['n']})**. These validation benchmarks are reused.",'',
  '| Stage | Update | IMDb accuracy | SST accuracy | IMDb teacher agreement | SST teacher agreement | Mean margin MSE |',
  '|---|---:|---:|---:|---:|---:|---:|']
 for r in history:
  v=r['validation'];lines.append(f"| {r['arm']} | {r['step']} | {100*v['imdb']['accuracy']:.4f}% | {100*v['sst']['accuracy']:.4f}% | {100*v['imdb']['agreement']:.4f}% | {100*v['sst']['agreement']:.4f}% | {v['mean_mse']:.6f} |")
 if (w/'test-results.json').exists():
  r=read(w/'test-results.json');nom=read(w/'nomination.json')['selected'];lines+=['','## Frozen official test comparison','',f"Validation nominated **{nom['arm']} at update {nom['step']}** before final test scoring. Both strict teacher thresholds {'passed' if r['beats_teacher_on_both'] else 'did not pass'}.",'','| Dataset | Classical teacher | Standalone Transformer | Difference |','|---|---:|---:|---:|']
  for d in ('imdb','sst'):
   z=np.load(w/f'test-{d}.npz');correct=sum(int((float(s)>0)==int(y)) for s,y in zip(z['logits'],z['labels']))
   assert correct==r[d]['correct'];verification['test/'+d]=dict(correct=correct,n=len(z['labels']),sha256=sha(w/f'test-{d}.npz'))
   q=r[d];lines.append(f"| {d.upper()} | {100*q['teacher_accuracy']:.4f}% ({q['teacher_correct']}/{q['n']}) | **{100*q['accuracy']:.4f}% ({q['correct']}/{q['n']})** | {100*(q['accuracy']-q['teacher_accuracy']):+.4f} pp |")
  lines+=['',f"Student equal-dataset mean: **{100*r['equal_dataset_mean']:.4f}%**. The average is secondary: success requires both individual scores to beat the teacher.",'',
   '[Download standalone model and saved core checkpoints](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-phrase-set-transformer-v1). Teacher and auxiliary supervision arrays are not included.']
  headline=f"**Phrase Transformer:** [Full results](experiments/phrase_set_transformer_v1/README.md): {100*r['imdb']['accuracy']:.2f}% IMDb, {100*r['sst']['accuracy']:.2f}% SST; {'beats the classical teacher on both reused tests' if r['beats_teacher_on_both'] else 'does not beat both teacher thresholds'}."
 else:
  lines+=['','## Stop decision','','No official test scoring occurred. The prespecified screen or two-domain validation requirement failed. There is no new test result or promoted replacement. All training histories and checkpoint files are preserved locally.']
  headline='**Phrase Transformer screen:** [Results](experiments/phrase_set_transformer_v1/README.md): stopped at the prespecified validation gate; no official test or model replacement.'
 lines+=['','## Verification, limits and reproduction','',
  'Saved predictions were independently recounted, and the data/source/weight hashes were checked. Tests cover tokenizer equivalence, permutation invariance, padding invariance, gradients through attention and embeddings, and absence of teacher/auxiliary state in the core model.','',
  'This is one seed, a teacher-informed tokenizer and supervision, and reused movie-sentiment benchmarks. The teacher’s historical training/test overlap is inherited rather than erased. Small count differences are not evidence of general statistical superiority. No claim about unrelated domains or guaranteed future non-regression is made. No paid APIs or external training resources were used.','',
  '[Prespecified plan](PLAN.md) · [Configuration](config.json) · [Freeze](results/training-freeze.json) · [Imitation gate](results/imitation-gate.json) · [Independent recount](results/recount.json)','',
  '```bash','python experiments/phrase_set_transformer_v1/test_model.py','python experiments/phrase_set_transformer_v1/prepare.py --archive /path/to/archive --out /path/to/new-run/data','python experiments/phrase_set_transformer_v1/train.py --work /path/to/new-run','# Only if nomination.json exists:','python experiments/phrase_set_transformer_v1/finalize.py --archive /path/to/archive --work /path/to/new-run','python experiments/phrase_set_transformer_v1/report.py --work /path/to/new-run','```','']
 (out/'recount.json').write_text(json.dumps(verification,indent=2)+'\n');(HERE/'README.md').write_text('\n'.join(lines))
 p=ROOT/'README.md';s=p.read_text();s=s.replace('**Detailed research history:**',headline+'\n\n**Detailed research history:**');p.write_text(s)
 p=ROOT/'reports/RESULTS.md';p.write_text(p.read_text()+'\n## December 29, 2026 UTC: phrase Transformer\n\n'+headline.replace('(experiments/','(../experiments/')+'\n')
 p=ROOT/'docs/research/CHRONOLOGICAL_RESEARCH_REPORT.md';p.write_text(p.read_text()+'\n## Follow-up: December 29, 2026 UTC — standalone phrase Transformer\n\n'+headline.replace('(experiments/','(../../experiments/')+'\n\nThe strict objective is improvement on both IMDb and SST over the classical teacher. The linked report retains the complete imitation and supervised-refinement histories, stopping decisions and verification. It is a phrase-token Set Transformer with training-only teacher explanations and no classical model at inference.\n')
 print(json.dumps(status,indent=2))
if __name__=='__main__':main()

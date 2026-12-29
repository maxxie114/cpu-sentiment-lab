"""Three prespecified neural weight averages; validation only with stricter gates."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'experiments/phrase_set_transformer_v1'
sys.path.insert(0,str(SOURCE))
from model import PhraseTransformer
from train import Corpus,evaluate
from prepare import read,save,sha

RECIPES={'strong_late':[('1.0',1000),('1.0',1500)],'strong_all':[('1.0',s) for s in (500,1000,1500)],'all_refinement':[(a,s) for a in ('0.25','1.0') for s in (500,1000,1500)]}
def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 parent=read(a.parent/'training-freeze.json');records={}
 for arm in ('0.25','1.0'):
  for r in read(a.parent/f'refine-{arm}-history.json'):records[(arm,r['step'])]=r
 files={}
 for arm,step in set(pair for recipe in RECIPES.values() for pair in recipe):
  r=records[(arm,step)];assert sha(Path(r['file']))==r['weights_sha256'];files[f'{arm}/{step}']=dict(file=r['file'],sha256=r['weights_sha256'])
 freeze=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),recipes=RECIPES,files=files,arch=parent['arch'],parent_freeze_sha256=sha(a.parent/'training-freeze.json'),source_sha256=sha(Path(__file__)),plan_sha256=sha(Path(__file__).with_name('PLAN.md')),minimum_correct={'imdb':2873,'sst':702},official_tests_accessed=False)
 save(a.out/'freeze.json',freeze)
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.mha.set_fastpath_enabled(False);assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.30)
 c=Corpus(a.parent/'data');results=[]
 for name,recipe in RECIPES.items():
  summed={}
  for arm,step in recipe:
   state=load_file(records[(arm,step)]['file'])
   for k,v in state.items():
    assert v.is_floating_point()
    if k not in summed:summed[k]=v.double()
    else:summed[k].add_(v.double())
  mean={k:(v/len(recipe)).float() for k,v in summed.items()};path=a.out/(name+'.safetensors');save_file(mean,str(path))
  model=PhraseTransformer(**parent['arch']).cuda();model.load_state_dict(mean,strict=True)
  metric=evaluate(model,c,'cuda',16384,a.out,name)
  record=dict(name=name,file=str(path),weights_sha256=sha(path),validation=metric,passes_gate=all(metric[d]['correct']>=freeze['minimum_correct'][d] for d in ('imdb','sst')))
  results.append(record);print(json.dumps(record),flush=True);del model,mean,summed,state
 eligible=[r for r in results if r['passes_gate']]
 save(a.out/'results.json',dict(candidates=results,official_tests_accessed=False))
 if eligible:
  tv=c.info['teacher_validation'];best=min(eligible,key=lambda r:(-min(r['validation'][d]['accuracy']-tv[d]['accuracy'] for d in ('imdb','sst')),-r['validation']['mean_accuracy'],r['validation']['mean_loss'],r['name']))
  save(a.out/'nomination.json',dict(selected=best,freeze_sha256=sha(a.out/'freeze.json'),selected_before_test=True));print('QUALIFIED',best['name'],flush=True)
 else:save(a.out/'complete.json',dict(status='validation_gate_failed',official_tests_accessed=False));print('STOP: no average clears both stronger gates',flush=True)
if __name__=='__main__':main()

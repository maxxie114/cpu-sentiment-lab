"""Post-hoc error overlap on the reused SST dev, not a model selection rule."""
import json
from pathlib import Path
import numpy as np
from cpu_sentiment.data import load_split,sha256

R=Path('/agent/workspace/recovery'); rows=load_split(R/'data'/'sst','dev'); y=np.array([r.label for r in rows]);n=len(rows)
items=[('fixed','rdrop-run','fixed-random-201-201','candidate')]
for run,names in [('rdrop-run',['two-pass-control-401','rdrop-401','two-pass-control-409','rdrop-409']),('anchor-run',['gold-only-401','gold-only-409']),('teacher-root-run',['teacher-root-401','teacher-root-409'])]:
 for name in names:items.append((name,run,name,None))
correct={};identity={}
for label,run,name,base in items:
 p=R/run/'dev'/f'{name}.json'; v=json.loads(p.read_text()); bundle=R/'candidate' if base else R/run/'arms'/name/'bundle'
 assert v['model_sha256']==sha256(bundle/'model.safetensors') and len(v['predictions'])==n
 if not base:
  done=json.loads((R/run/'arms'/name/'done.json').read_text()); assert done['bundle_sha256']['model.safetensors']==v['model_sha256']
 pred=np.array(v['predictions']); assert set(pred.tolist())<={0,1};correct[label]=pred==y
 identity[label]={'model_sha256':v['model_sha256'],'prediction_sha256':sha256(p),'correct':int(correct[label].sum())}
 fixed=correct['fixed']
others=np.stack([correct[k] for k in correct if k!='fixed'])
report=dict(dataset='repeatedly reused SST dev only',n=n,models=identity,
 fixed_errors=int((~fixed).sum()),fixed_errors_wrong_for_every_followup=int(((~fixed)&(~others.any(axis=0))).sum()),
 fixed_errors_corrected_by_at_least_one_followup=int(((~fixed)&others.any(axis=0)).sum()),
 fixed_correct_disrupted_by_at_least_one_followup=int((fixed&(~others.all(axis=0))).sum()),
 rdrop_vs_control_prediction_disagreements={str(s):int((correct[f'rdrop-{s}']!=correct[f'two-pass-control-{s}']).sum()) for s in [401,409]},
 warning='Post-hoc oracle-style overlap; same reused dev and correlated models. Not a real classifier, independent validation, model selection or a defensible promotion.',original_test_opened=False)
out=R/'error-diagnostic'/'report.json';out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='models'},indent=2))

"""Independent offline recount of frozen Jev choices and existing student predictions."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(value,message):
 if not value:raise ValueError(message)

def verify(out,archive,imdb):
 frozen=read(out/'freeze.json');cases=read(out/'cases.json');report=read(out/'report.json')
 require(sha(out/'cases.json')==frozen['cases_sha256'],'case identity')
 require(sha(out/'responses.jsonl')==report['response_sha256'] and sha(out/'freeze.json')==report['freeze_sha256'],'receipt identity')
 data=[json.loads(line) for line in (out/'responses.jsonl').read_text().splitlines()];rows={r['id']:r for r in data}
 require(len(data)==len(rows)==len(cases)==8047,'complete unique roster');require(set(rows)=={c['id'] for c in cases},'case keys')
 matrices={};incorrect={}
 for kind in ('sst','imdb_full','imdb_prefix'):
  selected=[c for c in cases if c['dataset']==kind];matrix=[[0,0],[0,0]];errors=0
  for c in selected:
   row=rows[c['id']];require(row['index']==c['index'] and row['dataset']==kind,'case alignment')
   require(1<=row['attempts']<=2 and row['input_tokens']>=0,'usage bounds')
   if row['status']!='ok':errors+=1;continue
   require(row['model']==frozen['model'] and type(row['prediction']) is int and row['prediction'] in (0,1),'version and prediction')
   matrix[c['label']][row['prediction']]+=1
  ref=report['jev'][kind];correct=matrix[0][0]+matrix[1][1]
  require(ref['n']==len(selected) and ref['errors']==errors and ref['successful']==len(selected)-errors and ref['correct']==correct and ref['accuracy_errors_as_wrong']==correct/len(selected),'Jev totals')
  matrices[kind]=dict(rows='gold negative, positive',columns='predicted negative, positive',matrix=matrix,errors=errors)
 held={int(k):v for k,v in read(archive/'held.json').items()};sst=[c for c in cases if c['dataset']=='sst']
 for mode in ('aligned','rotated','uniform'):
  count=total=0
  for p in sorted((archive/'predictions').glob('*-'+mode+'.json')):
   row=read(p);q,_,y=held[int(row['arm'].split('-')[0])]
   require(all(sst[i]['label']==target for i,target in zip(q,y)),'SST labels')
   for z,target in zip(row['logits'],y):count+=int(float(z[1])>float(z[0]))==target;total+=1
  ref=report['saved_transformers']['sst_'+mode];require(ref['correct']==count and ref['n']==total==12094 and ref['accuracy']==count/total,'SST saved-model recount')
  sample=[c for c in cases if c['dataset']=='imdb_full'];count=total=0
  for p in sorted((imdb/'predictions').glob('*-'+mode+'.npy')):
   logits=np.load(p,allow_pickle=False)
   for c in sample:
    z=logits[c['index']];count+=int(float(z[1])>float(z[0]))==c['label'];total+=1
  ref=report['saved_transformers']['imdb_'+mode];require(ref['correct']==count and ref['n']==total==10000 and ref['accuracy']==count/total,'IMDb saved-model recount')
 tokens=sum(r['input_tokens'] for r in data);requests=sum(r['attempts'] for r in data)
 require(tokens==report['input_tokens'] and requests==report['requests'] and abs(tokens*.042/1e6-report['estimated_usd'])<1e-12,'usage recount')
 return dict(verified=True,rows=8047,unique_sst=6047,unique_imdb=1000,model=frozen['model'],confusion_matrices=matrices,requests=requests,input_tokens=tokens,estimated_usd=report['estimated_usd'],label_order=['negative','positive'],verification='Independent scalar choices and cached-logit argmax; no API or model inference rerun')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--imdb',type=Path,required=True);a=p.parse_args();v=verify(a.out,a.archive,a.imdb)
 with (a.out/'verification.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
 print(json.dumps(v,indent=2))

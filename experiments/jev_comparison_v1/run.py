"""Frozen, zero-shot Jev comparison; credential stays in memory, outside artifacts."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='')
import argparse,base64,concurrent.futures,hashlib,importlib.util,json,subprocess,sys,threading,time,urllib.request,urllib.error
from pathlib import Path
R=Path(__file__).resolve().parents[2]
MODEL='jev-1.14.0'; ENDPOINT='https://api.typesafe.ai/v1/systemone'
QUESTION={'type':'choice','instructions':'Classify the overall sentiment toward the movie as positive or negative.','criteria':{'negative':'The overall opinion of the movie is unfavorable.','positive':'The overall opinion of the movie is favorable.'}}
HOST=os.environ.get('JEV_CREDENTIAL_SSH_HOST','')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def need(x,msg):
 if not x:raise RuntimeError(msg)
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def key_from_chatbot():
 need(bool(HOST),'Set JEV_CREDENTIAL_SSH_HOST to the authorized chatbot SSH host')
 code="from dotenv import dotenv_values; import sys; k=dotenv_values('.env').get('TYPESAFE_JEV_KEY',''); assert k; sys.stdout.write(k)"
 enc=base64.b64encode(code.encode()).decode()
 cmd='cd /d C:\\Users\\Administrator\\development\\wechat_bot && .venv-win312\\Scripts\\python.exe -c "import base64;exec(base64.b64decode(\''+enc+'\'))"'
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',HOST,cmd],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 need(result.returncode==0,'SSH credential read failed (output suppressed)');key=result.stdout.decode().strip();need(key and '\n' not in key,'invalid credential shape');return key

def prepare(a):
 import numpy as np,pyarrow.parquet as pq
 from transformers import BertTokenizerFast
 w=a.archive;sys.path.insert(0,str(w/'pr27/src'))
 from cpu_sentiment.repr_data import inputs
 clean,roots,_,_,_,_=inputs(w/'data',read(w/'pr27/configs/repr-prespecified.json'));lock=read(R/'experiments/fresh_seed_v1/evidence/lock.json')
 need(digest([[r.id,hashlib.sha256(r.text.encode()).hexdigest(),r.label] for r in clean])==lock['roster']['clean_rows'],'SST data identity')
 byid={r.id:i for i,r in enumerate(clean)};need(digest([byid[r.id] for r in roots])==lock['roster']['root_order'],'SST order')
 cases=[dict(id='sst:'+str(i),dataset='sst',index=i,text=r.text,label=r.label) for i,r in enumerate(roots)]
 imdb=a.imdb/'test-00000-of-00001.parquet';need(sha(imdb)=='b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da','IMDb identity');table=pq.read_table(imdb).to_pydict()
 salt='jev-comparison-v1-20261228';selected=[]
 for label in (0,1):
  pool=[i for i,y in enumerate(table['label']) if y==label];selected.extend(sorted(pool,key=lambda i:hashlib.sha256((salt+':'+str(i)).encode()).digest())[:500])
 selected.sort();tok=BertTokenizerFast(vocab_file=str(w/'weights/vocab.txt'),do_lower_case=True)
 for i in selected:
  text=table['text'][i];enc=tok(text,truncation=True,max_length=64,return_offsets_mapping=True);offsets=[(b,e) for b,e in enc['offset_mapping'] if e>b];prefix=text[:offsets[-1][1]]
  need(tok(prefix,truncation=True,max_length=64)['input_ids']==enc['input_ids'],'prefix token identity')
  for name,t in (('imdb_full',text),('imdb_prefix',prefix)):cases.append(dict(id=name+':'+str(i),dataset=name,index=i,text=t,label=table['label'][i]))
 need(len(cases)==8047,'case count');save(a.out/'cases.json',cases)
 freeze=dict(model=MODEL,endpoint=ENDPOINT,question=QUESTION,cases_sha256=sha(a.out/'cases.json'),source_sha256=sha(Path(__file__)),sst_roots=6047,imdb_sample=1000,imdb_class_counts=[500,500],imdb_indices=selected,sample_salt=salt,request_limit=16100,input_token_limit=20000000,usd_per_million_input_tokens=.042,concurrency=8,max_requests_per_second=8,max_attempts=2,labels_sent=False,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),limitations=['Jev is a pretrained API model with unknown benchmark training overlap','SST is an adaptive training-fold diagnostic, not a new independent test','IMDb subset chosen before Jev inference; earlier project IMDb tests already known','IMDb prefix preserves the same 62 content WordPieces as the native Transformer input','Full SST text may exceed student 62-content-token cap'])
 save(a.out/'freeze.json',freeze);print('Prepared 6,047 SST and 1,000 IMDb reviews (two input conditions). No API calls.',flush=True)

def run(a):
 freeze=read(a.out/'freeze.json');need(sha(Path(__file__))==freeze['source_sha256'] and sha(a.out/'cases.json')==freeze['cases_sha256'],'freeze identity');cases=read(a.out/'cases.json');key=key_from_chatbot()
 path=a.out/'responses.jsonl';done={}
 if path.exists():
  for line in path.read_text().splitlines():
   row=json.loads(line);need(row['id'] not in done,'duplicate response');done[row['id']]=row
 need(set(done)<={c['id'] for c in cases},'unknown response IDs')
 pending=iter(c for c in cases if c['id'] not in done);lock=threading.Lock();state={'next':0.,'pause':0.,'calls':sum(r['attempts'] for r in done.values()),'tokens':sum(r.get('input_tokens',0) for r in done.values()),'stop':False,'finished':len(done)}
 def reserve():
  with lock:
   if state['stop'] or state['calls']>=16100 or state['tokens']>=20000000:state['stop']=True;return False
   now=time.monotonic();when=max(now,state['next'],state['pause']);state['next']=when+.125;state['calls']+=1
  time.sleep(max(0.,when-time.monotonic()));return True
 with path.open('a',buffering=1) as output:
  def worker():
   while True:
    with lock:
     if state['stop']:return
     case=next(pending,None)
    if case is None:return
    row={'id':case['id'],'dataset':case['dataset'],'index':case['index'],'attempts':0,'input_tokens':0,'status':'error'};started=time.monotonic()
    payload={'model':MODEL,'state':case['text'],'questions':{'sentiment':QUESTION}}
    for attempt in range(2):
     if not reserve():return
     row['attempts']+=1
     try:
      req=urllib.request.Request(ENDPOINT,data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
      with urllib.request.urlopen(req,timeout=30) as response:data=json.load(response)
      usage=int(data.get('usage',{}).get('input_tokens',0));row['input_tokens']+=usage
      with lock:state['tokens']+=usage
      need(data.get('model')==MODEL,'response model changed');ans=data['answers']['sentiment'];need(ans['choice'] in ('negative','positive'),'invalid choice')
      row.update(status='ok',model=data['model'],prediction=int(ans['choice']=='positive'),probabilities=ans.get('probabilities',{}));break
     except urllib.error.HTTPError as e:
      row['error']='HTTP '+str(e.code)
      if e.code in (401,402,403):
       with lock:state['stop']=True
       break
      if e.code==429:
       try:delay=max(2.,float(e.headers.get('Retry-After','2')))
       except ValueError:delay=10.
       with lock:state['pause']=max(state['pause'],time.monotonic()+delay)
      elif e.code not in (408,500,502,503,504):break
     except Exception as e:row['error']=type(e).__name__
     time.sleep(1)
    row['seconds']=time.monotonic()-started
    with lock:
     output.write(json.dumps(row,allow_nan=False)+'\n');output.flush();state['finished']+=1
     if state['finished']%100==0:print(json.dumps({k:state[k] for k in ('finished','calls','tokens','stop')}),flush=True)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
   futures=[pool.submit(worker) for _ in range(8)]
   for f in futures:f.result()
 print('RUN END',json.dumps(state),flush=True)
 need(state['finished']==len(cases),'Run incomplete; saved results preserved. Resolve failure before explicit resume.')

def report(a):
 import numpy as np
 cases=read(a.out/'cases.json');rows={r['id']:r for r in map(json.loads,(a.out/'responses.jsonl').read_text().splitlines())};need(len(rows)==len(cases),'incomplete results');summary={}
 for name in ('sst','imdb_full','imdb_prefix'):
  subset=[c for c in cases if c['dataset']==name];ok=sum(rows[c['id']]['status']=='ok' for c in subset);correct=sum(rows[c['id']].get('prediction')==c['label'] for c in subset)
  summary[name]=dict(n=len(subset),successful=ok,errors=len(subset)-ok,correct=correct,accuracy_errors_as_wrong=correct/len(subset))
 comparisons={}
 for mode in ('aligned','rotated','uniform'):
  held={int(k):v for k,v in read(a.archive/'held.json').items()};total=0;n=0
  for p in (a.archive/'predictions').glob('*-'+mode+'.json'):
   r=read(p);total+=r['correct'];n+=r['n']
  comparisons['sst_'+mode]=dict(correct=total,n=n,accuracy=total/n)
  subset=[c for c in cases if c['dataset']=='imdb_full'];ix=[c['index'] for c in subset];gold=np.array([c['label'] for c in subset]);count=0;models=0
  for p in (a.imdb/'predictions').glob('*-'+mode+'.npy'):
   count+=int((np.load(p,allow_pickle=False)[ix].argmax(1)==gold).sum());models+=1
  need(models==10,'IMDb model roster');comparisons['imdb_'+mode]=dict(correct=count,n=1000*models,accuracy=count/(1000*models))
 result=dict(jev=summary,saved_transformers=comparisons,input_tokens=sum(r['input_tokens'] for r in rows.values()),requests=sum(r['attempts'] for r in rows.values()),response_sha256=sha(a.out/'responses.jsonl'),freeze_sha256=sha(a.out/'freeze.json'))
 result['estimated_usd']=result['input_tokens']*.042/1000000;save(a.out/'report.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','report'));p.add_argument('--archive',type=Path,required=True);p.add_argument('--imdb',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);globals()[a.action](a)

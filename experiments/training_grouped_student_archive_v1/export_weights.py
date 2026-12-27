"""Archive-only exporter. No model construction, scoring, data reader or network operation.
Usage: python -B export_weights.py RUN_ROOT TERMINAL_INVENTORY VOCAB_TXT NEW_ZIP
Requires torch (weights_only + mmap) and safetensors. Refuses overwrite.
"""
import sys,hashlib,json,zipfile,os,re
from pathlib import Path
import torch
from safetensors.torch import save,load

def sha(x):return hashlib.sha256(x).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def pretty(x):return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def pinned(p,h):
 assert p.is_file() and not p.is_symlink() and sha(p.read_bytes())==h,p.name

def put(z,k,x):
 i=zipfile.ZipInfo(k,(1980,1,1,0,0,0));i.create_system=3;i.external_attr=0o100644<<16;z.writestr(i,x,compress_type=zipfile.ZIP_STORED)

def identity(sd):
 m={}
 for k,v in sd.items():
  assert type(k)==str and torch.is_tensor(v) and v.dtype==torch.float32 and v.device.type=='cpu'
  m[k]=sha(str((str(v.dtype),list(v.shape))).encode()+v.detach().contiguous().numpy().tobytes())
 return sha(canonical(m))

def export(root,inventory,vocab,out):
 assert __debug__ and not out.exists() and not out.is_symlink();torch.set_num_threads(1)
 protocol='3d5e91994ad96f56d6d9d73a2a30179b10b68f5de0d366d804169b6d103fc08e';pinned(root/'protocol.json',protocol);pinned(inventory,'d64a0fb306701714dc4e9490faf2564619ab7cdc60864577aec7d121098925c8');vhash='07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3';pinned(vocab,vhash)
 data=json.loads(inventory.read_bytes());rows=data['entries'];plan=json.loads((root/'protocol.json').read_bytes())['plan'];assert [r['arm'] for r in rows]==plan['order'] and len(rows)==30 and len(set(plan['order']))==30 and data['protocol']==protocol
 config=dict(kind='grouped_wordpiece_transformer_v1',model_class='Student',arch=plan['arch'],id2label={'0':'negative','1':'positive'},max_length=64,parameters=1062786,initialization='random',pretrained_neural_weights=False,pretrained_neural_supervision=False,pretrained_segmentation=True,endpoint_step=1104,protocol_sha256=protocol,status='UNEVALUATED',recommended=False)
 tok=dict(tokenizer_class='BertTokenizerFast',do_lower_case=True,model_max_length=64,strip_accents=None,pad_token='[PAD]',cls_token='[CLS]',sep_token='[SEP]',unk_token='[UNK]',mask_token='[MASK]')
 notice='''# PR77 grouped students — UNEVALUATED archival weights

Thirty distinct terminal checkpoints from five held-out training blocks, two starts and three treatments. No evaluation, selection, accuracy claim or replacement of v0.5.0. No official test result. These are not 30 replicas of a production model; each excludes its own block. The original study was cancelled before joint freeze or scoring. Archiving the tensors does not constitute a study freeze.

Each file is a bare, unmodified FP32 PyTorch state dictionary serialized as Safetensors. Use the matching `Student` class in the companion source archive (`model_definition.py`), with `config.json` → `arch`, and strict state loading. Not a Transformers AutoModel. The tokenizer is uncased WordPiece with [CLS], [SEP], max 64 including special tokens, padding ID 0; see tokenizer_config.json. Class 0 negative, 1 positive. `uniform` uses smoothed gold only. `aligned` mixes smoothed gold and fresh training-only cross-fitted lexical supervision; `rotated` uses its matched rotation control. No pretrained neural teacher or inherited neural weights. No optimizer, training RNG, per-step records, examples, or predictions.

Vocabulary provenance: vocab.txt from distilbert/distilbert-base-uncased-finetuned-sst-2-english at revision 714eb0fa89d2f80546fda750413ed43d93601a13, inherited BERT uncased segmentation only. Not that model’s parameters. See its upstream model card for attribution and licensing. Vocab SHA-256: '''+vhash+'\n'
 entries=[];manifest={};schema=None
 with zipfile.ZipFile(out,'x') as z:
  def add(name,b):
   assert name not in manifest;put(z,name,b);manifest[name]=sha(b)
  for f,x in [('README.md',notice.encode()),('config.json',pretty(config)),('tokenizer_config.json',pretty(tok)),('vocab.txt',vocab.read_bytes())]:add(f,x)
  for r in rows:
   arm=r['arm'];assert re.fullmatch('[0-4]-(601|607)-(uniform|aligned|rotated)',arm);folder=root/'arms'/arm;step=folder/'step-1104';path=step/'state.pt';pinned(path,r['payload']);pinned(folder/'done.json',r['done']);done=json.loads((folder/'done.json').read_bytes());pinned(step/'record.json',done['terminal']);rec=json.loads((step/'record.json').read_bytes());assert r['payload']==rec['payload'] and r['bytes']==path.stat().st_size==rec['bytes'] and rec['model']==done['model']
   state=torch.load(path,weights_only=True,map_location='cpu',mmap=True);assert set(state)=={'model','opt','rng','trace','stats','binding','step'} and state['step']==rec['step']==1104 and state['binding']==rec['binding'];sd=state['model'];assert len(sd)==35 and sum(t.numel() for t in sd.values())==1062786;assert identity(sd)==rec['model']
   fields={n:list(t.shape) for n,t in sd.items()};schema=fields if schema is None else schema;assert fields==schema
   encoded=save({n:sd[n].detach().contiguous() for n in sorted(sd)});assert identity(load(encoded))==rec['model'];key=f'weights/{arm}.safetensors';add(key,encoded)
   b,s,t=arm.split('-');entries.append(dict(file=key,block=int(b),seed=int(s),treatment=t,bytes=len(encoded),sha256=sha(encoded),model_digest=rec['model'],evaluated=False));del state,sd,encoded
  assert len(set(v['model_digest'] for v in entries))==30
  add('manifest.json',pretty(dict(status='UNEVALUATED',tensors_per_state=35,shapes=schema,entries=entries)))
  put(z,'SHA256SUMS',''.join(f'{manifest[n]}  {n}\n' for n in sorted(manifest)).encode())
 with zipfile.ZipFile(out) as z:
  assert len(z.namelist())==36 and set(z.namelist())==set(manifest)|{'SHA256SUMS'} and z.testzip() is None
  for n,h in manifest.items():assert sha(z.read(n))==h
  for e in entries:assert identity(load(z.read(e['file'])))==e['model_digest']
 h=hashlib.sha256()
 with out.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 print(out.name,out.stat().st_size,h.hexdigest(),'36 members; 30 distinct models, 35 FP32 tensors each; all tensor identities match original records')
if __name__=='__main__':export(*map(Path,sys.argv[1:]))

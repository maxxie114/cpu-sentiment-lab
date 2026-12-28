"""Separate, evaluation-only reproduction of the 30 archived endpoints.
Prepare verifies original data/model/split identities before any forward pass.
Score is single-use; audit reuses saved logits and never runs a model.
"""
import argparse, hashlib, importlib.util, json, os, platform, sys, time
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
R=Path(__file__).resolve().parents[2]
E=R/'experiments'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def save(p,x):
    with p.open('x') as f: json.dump(x,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def models(w):
    from safetensors.torch import load_file
    entries=read(E/'training_grouped_student_archive_v1/final30-weights.json')['entries']; out={}
    for ent in entries:
        p=w/'weights'/ent['file']; need(p.stat().st_size==ent['bytes'] and sha(p)==ent['sha256'],'weight file mismatch')
        state=load_file(str(p)); hashes={}
        for n,t in state.items():
            t=t.contiguous(); h=hashlib.sha256(str((str(t.dtype),list(t.shape))).encode()); h.update(memoryview(t.numpy()).cast('B')); hashes[n]=h.hexdigest()
        need(digest(hashes)==ent['model_digest'],'tensor identity mismatch'); out[p.stem]=ent['model_digest']
    need(len(out)==30,'model inventory'); return out

def prepare(w):
    sys.path.insert(0,str(w/'pr27/src'))
    from cpu_sentiment.repr_data import inputs
    from transformers import BertTokenizerFast
    lock=read(E/'fresh_seed_v1/evidence/lock.json'); cfg=w/'pr27/configs/repr-prespecified.json'
    for p in [*sorted((w/'data').rglob('*')),cfg,w/'weights/vocab.txt']:
        if p.is_file(): need(p.name in lock['inputs'] and sha(p)==lock['inputs'][p.name],'input hash: '+p.name)
    clean,roots,internal,_,_,_=inputs(w/'data',read(cfg)); byid={r.id:i for i,r in enumerate(clean)}; ix=[byid[r.id] for r in roots]
    need((len(clean),len(roots),len(internal))==(66215,6047,864),'row counts')
    need(digest([[r.id,hashlib.sha256(r.text.encode()).hexdigest(),r.label] for r in clean])==lock['roster']['clean_rows'],'row identity')
    need(digest(ix)==lock['roster']['root_order'],'root order')
    tok=BertTokenizerFast(vocab_file=str(w/'weights/vocab.txt'),do_lower_case=True)
    seq=tok([r.text for r in clean],truncation=True,max_length=64,padding=False,return_attention_mask=False)['input_ids']
    need(all(s[0]==101 and s[-1]==102 for s in seq),'special tokens')
    content=[tuple(s[1:-1]) for s in seq]; root=[content[i] for i in ix]; keep=set(ix); phrases={}
    for i,s in enumerate(content):
        if i not in keep: need(phrases.setdefault(s,clean[i].label)==clean[i].label,'token label conflict')
    need(len(set(root))==6047 and len(phrases)==60163 and not set(root).intersection(phrases),'token inventory')
    rows=root+list(phrases)
    cc=module('components_eval',E/'nested_lexical_student_v1/prefit/nested-student/components.py')
    gt=module('graph_eval',E/'training_component_feasibility_v1/graph_tools.py')
    spans,bags=cc.relations(rows); need((spans,bags)==cc.check_edges(rows),'independent graph')
    parts=sorted(cc.groups(len(rows),spans|bags)); which=gt.assign(parts,6047,len(rows)); summary=gt.split_summary(which,parts,6047,spans,bags)
    need(summary==read(E/'training_component_feasibility_v1/aggregate.json')['proposed'],'original split commitment')
    represented=[p for p in parts if p[0]<6047]; lookup={i:j for j,p in enumerate(represented) for i in p if i<6047}; groups=[lookup[i] for i in range(6047)]
    pre=read(E/'training_grouped_student_preflight_v1/preflight.json'); need(gt.tag(groups)==pre['group_order'],'original group order')
    held={}
    for k in range(5):
        q=[i for i in range(6047) if which[i]==k]; fit=[i for i in range(len(rows)) if which[i]!=k]; ref=pre['blocks'][str(k)]['outer']
        need(gt.tag(q)==ref['query_hash'] and gt.tag(fit)==ref['fit_hash'],'preflight split')
        held[k]=(q,[[101,*root[i],102] for i in q],[roots[i].label for i in q])
    md=models(w); save(w/'held.json',held); save(w/'groups.json',groups)
    sources=[Path(__file__),E/'training_grouped_student_archive_v1/model_definition.py',*[(E/'training_grouped_student_adapter_v1')/n for n in ('analysis.py','independent.py','guard.py','contracts.py')]]
    freeze=dict(kind='separate_archival_evaluation',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),models=md,held_sha256=sha(w/'held.json'),groups_sha256=sha(w/'groups.json'),sources={str(p.relative_to(R)):sha(p) for p in sources},split=summary,clean_rows=lock['roster']['clean_rows'],root_order=lock['roster']['root_order'],architecture=read(w/'weights/config.json')['arch'],platform=platform.platform(),python=platform.python_version(),draws=20000,bootstrap_seed=20270115,batch=128,threads=2)
    save(w/'freeze.json',freeze); print('PREPARED: all 30 tensors and original row/split/group commitments verified.',flush=True)

def bound(w):
    f=read(w/'freeze.json')
    need(sha(w/'held.json')==f['held_sha256'] and sha(w/'groups.json')==f['groups_sha256'],'prepared data changed')
    for path,h in f['sources'].items(): need(sha(R/path)==h,'source changed: '+path)
    return f,{int(k):v for k,v in read(w/'held.json').items()},read(w/'groups.json')

def score(w):
    import torch
    from safetensors.torch import load_file
    f,held,groups=bound(w); need(models(w)==f['models'],'models changed')
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    # Original CPU utility leaves MHA fastpath at PyTorch default; preserve it.
    md=module('archive_model',E/'training_grouped_student_archive_v1/model_definition.py')
    gt=module('graph_eval',E/'training_component_feasibility_v1/graph_tools.py')
    save(w/'score-started.json',dict(freeze=sha(w/'freeze.json'),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    (w/'predictions').mkdir(); marker=sha(w/'score-started.json')
    for name,identity in f['models'].items():
        k=int(name.split('-')[0]); q,seq,y=held[k]; model=md.Student(**f['architecture']); model.load_state_dict(load_file(str(w/'weights/weights'/(name+'.safetensors'))),strict=True); model.eval(); out=[]
        with torch.inference_mode():
            for start in range(0,len(seq),128):
                batch=seq[start:start+128]; ids=torch.zeros((len(batch),max(map(len,batch))),dtype=torch.long); mask=torch.zeros_like(ids,dtype=torch.bool)
                for i,s in enumerate(batch): ids[i,:len(s)]=torch.tensor(s); mask[i,:len(s)]=True
                out.append(model(ids,mask))
        z=torch.cat(out); need(bool(torch.isfinite(z).all()),'nonfinite logits'); pred=z.argmax(1); target=torch.tensor(y)
        row=dict(arm=name,indices=gt.tag(q),marker=marker,model=identity,n=len(q),correct=int((pred==target).sum()),cross_entropy=float(torch.nn.functional.cross_entropy(z,target)),predictions=pred.tolist(),logits=z.tolist())
        save(w/'predictions'/(name+'.json'),row); print(name,row['correct'],row['n'],flush=True)
    save(w/'score-complete.json',dict(marker=marker,predictions={p.name:sha(p) for p in sorted((w/'predictions').glob('*.json'))}))

def audit(w):
    f,held,groups=bound(w); done=read(w/'score-complete.json'); records={p.stem:read(p) for p in sorted((w/'predictions').glob('*.json'))}
    need(done['predictions']=={p.name:sha(p) for p in sorted((w/'predictions').glob('*.json'))},'prediction digest')
    sys.path.insert(0,str(E/'training_grouped_student_adapter_v1')); import analysis,independent
    args=(records,held,groups,f['models'],done['marker'])
    report=analysis.evaluate(*args); second=independent.evaluate(*args); independent.agree(report,second)
    save(w/'report.json',report); save(w/'independent.json',second); print(json.dumps(report['pooled'],indent=2),flush=True); print('Independent analysis agrees. Decision:',report['decision'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('prepare','score','audit')); p.add_argument('--work',type=Path,required=True); a=p.parse_args(); globals()[a.action](a.work.resolve())
